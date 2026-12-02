"""Coordinate key writes with strict two-phase locking and deadlock recovery.

The same module also publishes a paginated change log of every successful
non-empty commit and a read-only :class:`Replica` that follows a single
:class:`Store` through a separate SQLite file. :class:`Store` can additionally
restrict tenant-shaped keys to a persisted authorization list and hand one
tenant to another file with :meth:`Store.move_tenant`.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from threading import RLock

_MAX_BATCH_KEYS = 32
_MAX_LIVE_BATCHES = 128
_MAX_KEY_BYTES = 256
_MAX_VALUE_BYTES = 64 * 1024
_MAX_BATCH_TOTAL_BYTES = 256 * 1024
_DEFAULT_RETAINED_COMMITS = 32
_MIN_RETAINED_COMMITS = 2
_MAX_RETAINED_COMMITS = 128
_UPSERT = ('INSERT INTO records VALUES (?,?) ON CONFLICT(key) '
           'DO UPDATE SET data=excluded.data')
_TENANT_KEY = re.compile(r'tenant/([a-z][a-z0-9-]{0,31})/.')
_MAX_OWNED_TENANTS = 64
_MAX_MOVE_KEYS = 96
_MAX_MOVE_TOTAL_BYTES = 4 * 1024 * 1024

# Immutable asset catalog and live channel limits.
_MAX_ASSET_BATCH = 32
_MAX_ASSET_VALUE = 64 * 1024
_MAX_ASSET_BATCH_TOTAL = 256 * 1024
_MAX_CATALOG_ASSETS = 4096
_MAX_CHANNELS = 64
_MAX_CHANNEL_WRITES = 32
_MAX_REACHABLE_ASSETS = 128
_ASSET_KEY_RE = re.compile(r'asset/([0-7])/([0-9a-f]{64})')
_CHANNEL_NAME_RE = re.compile(r'[a-z][a-z0-9-]{0,31}')
_LIVE_PREFIX = 'live/'

# Fork/trial-run branches live in their own tables in the master SQLite file.
_MAX_BRANCHES = 4
_MAX_BRANCH_KEYS = 256
_MAX_BRANCH_DRAFTS = 32
_MAX_BRANCH_DRAFT_BYTES = 256 * 1024
_BRANCH_NAME_RE = re.compile(r'[a-z][a-z0-9-]{0,31}')

# Offline release delivery: one captured package pins one fixed committed
# moment of 1..16 live channels; at most two packages stay undeleted and the
# union of their reachable assets is capped at 256 distinct keys.
_MAX_RELEASE_CHANNELS = 16
_MAX_RELEASES = 2
_MAX_RELEASE_ASSETS = 256
_RELEASE_PAGE_LIMIT = 32

# Isolated deployment target quota and staging limits.
_TARGET_CAPACITY_MIN = 1
_TARGET_CAPACITY_MAX = 32 * 1024 * 1024
_TARGET_ASSET_VALUE_MIN = 1
_TARGET_STAGE_MAX_ROWS = 32
_TARGET_STAGE_MAX_BYTES = 256 * 1024


class AssetRejected(Exception):
    """An asset upload, channel write or deployment read was refused.

    ``reason`` is one of ``'invalid_record'`` (malformed content),
    ``'capacity'`` (a published limit was exceeded), ``'missing_asset'``
    (a referenced asset is not in the catalog; ``key`` names it) or
    ``'channel_changed'`` (a deployment read is stale; ``key`` is the
    complete ``live/`` key).
    """

    def __init__(self, reason, key=None):
        super().__init__(reason, key)
        self.reason = reason
        self.key = key


class DeploymentRejected(Exception):
    """A release capture or offline deployment step was refused.

    ``reason`` is one of ``'capacity'`` (a package/asset/quota limit was
    exceeded; for a target :meth:`DeploymentTarget.begin_release` the
    ``required`` attribute holds the total billed byte count),
    ``'invalid_manifest'`` (the manifest shape, version, channel/asset lists or
    closure are wrong; ``key`` names the offending asset when known),
    ``'invalid_asset'`` (a staged row is not listed or fails key/length/SHA-256
    or dependency-header checks; ``key`` names it),
    ``'missing_asset'`` (a required asset's bytes are not saved on the target;
    ``key`` names the actual missing key) or ``'busy'`` (another pending
    package must be activated or cancelled first).
    """

    def __init__(self, reason, key=None, *, required=None):
        super().__init__(reason, key)
        self.reason = reason
        self.key = key
        self.required = required


class DeadlockVictim(Exception):
    pass


class BatchFull(Exception):
    pass


class NamespaceDenied(Exception):
    """A write or condition touches a tenant this store does not own."""

    def __init__(self, tenant):
        super().__init__(tenant)
        self.tenant = tenant


class TenantMoveRejected(Exception):
    """A tenant handoff was refused without changing either side."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class BatchMismatch(Exception):
    """A batch attempt saw an ``expect`` condition that no longer matches."""

    def __init__(self, ticket, key, expected, actual):
        super().__init__(ticket, key, expected, actual)
        self.ticket = ticket
        self.key = key
        self.expected = expected
        self.actual = actual


class ChangeGap(Exception):
    """The requested change revision has been trimmed from the master."""

    def __init__(self, after, oldest):
        super().__init__(after, oldest)
        self.after = after
        self.oldest = oldest


class SnapshotBusy(Exception):
    """Only one open snapshot is allowed at a time."""


class BranchRejected(Exception):
    """A branch promotion was refused without changing production.

    ``reason`` is ``'conflict'`` (some key's baseline, proposal and current
    production value all differ; ``key`` names the first such key in Python
    order) or ``'write_busy'`` (an actual write key is held by an old
    transaction or protected by an unfinished ticket; ``key`` names the
    first blocked key). The branch, its baseline and its drafts stay intact.
    """

    def __init__(self, reason, key=None):
        super().__init__(reason, key)
        self.reason = reason
        self.key = key


def _tenant_name(key):
    if not isinstance(key, str):
        return None
    match = _TENANT_KEY.match(key)
    return match.group(1) if match is not None else None


def _validate_tenant_name(name):
    return (isinstance(name, str)
            and re.fullmatch(r'[a-z][a-z0-9-]{0,31}', name) is not None)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class Transaction:
    writes: dict = field(default_factory=dict)
    waiting: str = None


@dataclass
class _Batch:
    ticket: int
    writes: dict
    expect: dict
    paused: bool = False


@dataclass(frozen=True)
class WriteResult:
    staged: bool
    victim: int = None


@dataclass
class _SweepState:
    """Per-Store progress of one reclamation round; never persisted."""
    watermark: str = ''
    done: bool = False


class _Snapshot:
    """Page of ``records`` pinned when the snapshot was opened."""

    def __init__(self, store, revision, total):
        self.revision = revision
        self._store = store
        self._total = total
        self._offset = 0
        self._finished = False
        self._closed = False

    def next_page(self, limit=32):
        store = self._store
        with store._mutex:
            if self._finished or self._closed:
                raise ValueError('snapshot is already finished')
            if not _is_int(limit) or not 1 <= limit <= _MAX_BATCH_KEYS:
                raise ValueError('limit must be an integer between 1 and 32')
            with closing(store._connect()) as db:
                rows = tuple(
                    (key, data)
                    for key, data in db.execute(
                        'SELECT key, data FROM snapshot_rows '
                        'ORDER BY key LIMIT ? OFFSET ?',
                        (limit, self._offset)))
            self._offset += len(rows)
            done = self._offset >= self._total
            if done:
                self._release_locked()
            return rows, done

    def close(self):
        with self._store._mutex:
            if self._closed:
                return
            self._release_locked()
            self._closed = True

    def _release_locked(self):
        if not self._finished and not self._closed:
            try:
                with closing(self._store._connect()) as db:
                    db.execute('DROP TABLE IF EXISTS snapshot_rows')
            except sqlite3.Error:
                # The next open_snapshot drops a stale table; the slot must
                # still be released so the store stays usable.
                pass
        self._finished = True
        self._store._snapshot_active = False


class Store:
    def __init__(self, path, *, retained_commits=None, owned_tenants=None,
                 managed_assets=False):
        self.path = path
        self._mutex = RLock()
        self._next_id = 1
        self._open = {}
        self._owners = {}
        self._victims = set()
        self._next_ticket = 1
        self._batches = {}
        self._snapshot_active = False
        # In-memory sweep progress; None means no sweep is running. Sweep
        # progress only needs to survive for this Store instance.
        self._sweep = None
        if retained_commits is not None and (
                not _is_int(retained_commits)
                or not _MIN_RETAINED_COMMITS <= retained_commits
                <= _MAX_RETAINED_COMMITS):
            raise ValueError('retained_commits must be an integer between 2 and 128')
        owned = self._validate_owned_tenants(owned_tenants)
        with closing(self._connect()) as db, db:
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if 'records' not in tables:
                db.execute(
                    'CREATE TABLE records '
                    '(key TEXT PRIMARY KEY, data BLOB NOT NULL)')
            if 'meta' not in tables:
                db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL)')
                db.execute('CREATE TABLE revisions '
                           '(revision INTEGER PRIMARY KEY, nrows INTEGER NOT NULL)')
                db.execute('CREATE TABLE changes ('
                           'revision INTEGER NOT NULL, key TEXT NOT NULL, '
                           'data BLOB NOT NULL, PRIMARY KEY (revision, key))')
                retained = (_DEFAULT_RETAINED_COMMITS if retained_commits is None
                            else retained_commits)
                db.executemany('INSERT INTO meta VALUES (?,?)', (
                    ('revision', 0), ('retained', retained)))
                # An existing records table becomes revision 0 verbatim.
                self._revision = 0
                self._retained = retained
            else:
                self._revision = db.execute(
                    "SELECT value FROM meta WHERE key='revision'").fetchone()[0]
                self._retained = db.execute(
                    "SELECT value FROM meta WHERE key='retained'").fetchone()[0]
                if retained_commits is not None \
                        and retained_commits != self._retained:
                    raise ValueError(
                        'retained_commits cannot be changed on an existing '
                        'store (stored=%d, requested=%d)'
                        % (self._retained, retained_commits))
            self._init_tenancy(db, owned, owned_tenants is not None)
            self._init_assets(db, bool(managed_assets))
            self._init_branches(db)

    @staticmethod
    def _validate_owned_tenants(owned_tenants):
        """Freeze and validate the optional initial tenant list."""
        if owned_tenants is None:
            return None
        if not isinstance(owned_tenants, (list, tuple)):
            raise ValueError(
                'owned_tenants must be a list or tuple of tenant names')
        if len(owned_tenants) > _MAX_OWNED_TENANTS:
            raise ValueError('owned_tenants may list at most 64 tenants')
        frozen = tuple(owned_tenants)
        if len(set(frozen)) != len(frozen):
            raise ValueError('owned_tenants must not repeat a tenant name')
        for name in frozen:
            if not _validate_tenant_name(name):
                raise ValueError('invalid tenant name: %r' % (name,))
        return frozen

    def _init_tenancy(self, db, requested, explicit):
        """Load or enable persistent tenant authorization inside ``db``."""
        db.execute('CREATE TABLE IF NOT EXISTS tenant_meta '
                   '(key TEXT PRIMARY KEY, value TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS tenant_owned '
                   '(name TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS tenant_archive ('
                   'tenant TEXT NOT NULL, key TEXT NOT NULL, '
                   'data BLOB NOT NULL, PRIMARY KEY (tenant, key))')
        db.execute('CREATE TABLE IF NOT EXISTS tenant_moves ('
                   'name TEXT PRIMARY KEY, dest TEXT NOT NULL, '
                   'state TEXT NOT NULL, nkeys INTEGER NOT NULL)')
        enabled_row = db.execute(
            "SELECT value FROM tenant_meta WHERE key='enabled'").fetchone()
        if enabled_row is None:
            if requested is None:
                # Not enabled: the store keeps the original, unrestricted rules.
                self._tenancy_enabled = False
                self._owned = None
                return
            db.executemany('INSERT INTO tenant_owned (name) VALUES (?)',
                           ((name,) for name in requested))
            # Existing tenant-shaped rows must already belong to this list.
            for key in (row[0] for row in db.execute('SELECT key FROM records')):
                tenant = _tenant_name(key)
                if tenant is not None and tenant not in requested:
                    raise ValueError(
                        'records contain tenant %r outside owned_tenants'
                        % (tenant,))
            db.execute("INSERT INTO tenant_meta VALUES ('enabled', '1')")
            self._tenancy_enabled = True
            self._owned = frozenset(requested)
            return
        if explicit:
            raise ValueError('tenant authorization is already enabled for this store')
        self._tenancy_enabled = True
        self._owned = frozenset(
            row[0] for row in db.execute('SELECT name FROM tenant_owned'))

    @staticmethod
    def _tenancy_on(db):
        return db.execute(
            "SELECT 1 FROM tenant_meta WHERE key='enabled'").fetchone() is not None

    def _denied_tenant(self, keys, db, *, for_conditions=False):
        """The first unowned tenant (Python order) among ``keys``, if any.

        Ownership is read from the persisted ``tenant_owned`` table (not the
        in-memory snapshot) so an open store sees a handoff another process
        made; a not-yet-enabled store falls back to the original rules, except
        that archived handoff bytes can never satisfy a condition.
        """
        enabled = self._tenancy_on(db)
        denied = {}
        for key in keys:
            tenant = _tenant_name(key)
            if tenant is None:
                continue
            if tenant in denied:
                continue
            if enabled:
                owned = db.execute(
                    'SELECT 1 FROM tenant_owned WHERE name=?',
                    (tenant,)).fetchone() is not None
                if not owned:
                    denied[tenant] = tenant
            elif for_conditions:
                row = db.execute(
                    'SELECT tenant FROM tenant_archive WHERE key=?',
                    (key,)).fetchone()
                if row is not None:
                    denied[tenant] = row[0]
        return min(denied.values()) if denied else None

    def _connect(self):
        return sqlite3.connect(self.path, timeout=2)

    def _connect_immediate(self):
        """Connection with explicit transaction control for the handoff."""
        return sqlite3.connect(self.path, timeout=2, isolation_level=None)

    # ------------------------------------------------------------------
    # Immutable asset catalog (separate key space from records)
    # ------------------------------------------------------------------
    def _init_assets(self, db, requested):
        """Load or enable the persisted immutable asset catalog.

        The catalog lives in its own ``assets`` table and never appears in
        ``records`` queries or the change log. A store that never enabled it
        keeps the original rules, including plain ``live/`` keys.
        """
        # A sweep that died with the process leaves only scratch tables;
        # progress is per-Store, so drop them and start clean.
        for name in ('sweep_roots', 'sweep_reach', 'sweep_frontier'):
            db.execute('DROP TABLE IF EXISTS %s' % name)
        enabled_row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='assets'"
        ).fetchone()
        if enabled_row is None:
            if not requested:
                self._assets_enabled = False
                return
            if db.execute(
                    "SELECT 1 FROM records WHERE key GLOB ? LIMIT 1",
                    (_LIVE_PREFIX + '*',)).fetchone() is not None:
                raise ValueError(
                    'cannot enable managed assets: records already contain '
                    'live/ keys; the original records remain accessible')
            db.execute('CREATE TABLE assets ('
                       'key TEXT PRIMARY KEY, data BLOB NOT NULL)')
            self._assets_enabled = True
            self._init_release_tables(db)
            return
        # The catalog is persisted: omitting the flag (or passing True)
        # reopens it; the catalog state is authoritative.
        self._assets_enabled = True
        self._init_release_tables(db)

    @staticmethod
    def _init_release_tables(db):
        """Durable capture packages and their pinned key sets.

        Only metadata (selections, key order and sizes) is stored here: the
        captured bytes stay in the immutable ``assets`` catalog and the
        package roots are registered as extra sweep protection roots, so a
        later reclamation round keeps exactly the captured closure until the
        package is dropped.
        """
        db.execute('CREATE TABLE IF NOT EXISTS release_packages ('
                   'name TEXT PRIMARY KEY, revision INTEGER NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS release_channels ('
                   'package TEXT NOT NULL, channel TEXT NOT NULL, '
                   'root TEXT, PRIMARY KEY (package, channel))')
        db.execute('CREATE TABLE IF NOT EXISTS release_assets ('
                   'package TEXT NOT NULL, key TEXT NOT NULL, '
                   'ordinal INTEGER NOT NULL, size INTEGER NOT NULL, '
                   'PRIMARY KEY (package, key))')

    def _require_assets(self):
        if not self._assets_enabled:
            raise ValueError('managed assets are not enabled for this store')

    @staticmethod
    def _parse_asset_key(key):
        """Return ``(rank, digest)`` for a complete asset key, else ``None``."""
        if not isinstance(key, str):
            return None
        match = _ASSET_KEY_RE.fullmatch(key)
        if match is None:
            return None
        return int(match.group(1)), match.group(2)

    @classmethod
    def _validate_asset_value(cls, key, value):
        """Validate one complete asset key/value pair.

        Raises :class:`AssetRejected` with ``'invalid_record'`` on any
        structural problem. Returns the normalized dependency tuple.
        """
        parsed = cls._parse_asset_key(key)
        if parsed is None:
            raise AssetRejected('invalid_record', key)
        rank, digest = parsed
        if not isinstance(value, bytes) or len(value) > _MAX_ASSET_VALUE:
            raise AssetRejected('invalid_record', key)
        if hashlib.sha256(value).hexdigest() != digest:
            raise AssetRejected('invalid_record', key)
        newline = value.find(b'\n')
        if newline < 0:
            raise AssetRejected('invalid_record', key)
        header = value[:newline]
        try:
            header_text = header.decode('ascii')
        except UnicodeDecodeError:
            raise AssetRejected('invalid_record', key) from None
        deps = ()
        if header_text:
            deps = tuple(header_text.split(','))
            if len(deps) > 4 or len(set(deps)) != len(deps):
                raise AssetRejected('invalid_record', key)
        for dep in deps:
            dep_parsed = cls._parse_asset_key(dep)
            if dep_parsed is None or dep_parsed[0] >= rank:
                raise AssetRejected('invalid_record', key)
        return deps

    def put_assets(self, assets):
        """Insert one batch of immutable assets atomically.

        Referenced dependencies may still be missing: pointing at an asset
        before it exists is allowed, and a key reclaimed by an earlier sweep
        can be uploaded again. Re-uploading an identical existing key is a
        no-op.
        """
        self._require_assets()
        if not isinstance(assets, dict) or not assets:
            raise ValueError('assets must be a nonempty mapping')
        if len(assets) > _MAX_ASSET_BATCH:
            raise AssetRejected('capacity')
        total = 0
        prepared = []
        for key, value in assets.items():
            if not isinstance(value, bytes):
                raise ValueError('asset values must be bytes')
            self._validate_asset_value(key, value)
            total += len(value)
            prepared.append((key, value))
        if total > _MAX_ASSET_BATCH_TOTAL:
            raise AssetRejected('capacity')
        with self._mutex:
            with self._write_transaction() as db:
                row = db.execute('SELECT COUNT(*) FROM assets').fetchone()
                if row[0] >= _MAX_CATALOG_ASSETS:
                    raise AssetRejected('capacity')
                new_keys = []
                inserts = []
                for key, value in prepared:
                    existing = db.execute(
                        'SELECT data FROM assets WHERE key=?',
                        (key,)).fetchone()
                    if existing is not None:
                        if existing[0] != value:
                            # An immutable key may never gain new bytes.
                            raise AssetRejected('invalid_record', key)
                        continue
                    new_keys.append(key)
                    inserts.append((key, value))
                if row[0] + len(inserts) > _MAX_CATALOG_ASSETS:
                    raise AssetRejected('capacity')
                db.executemany('INSERT INTO assets (key, data) VALUES (?,?)',
                               inserts)
                if self._sweep is not None and new_keys:
                    # First landing of these keys makes them protection
                    # roots for the running sweep.
                    db.executemany(
                        'INSERT OR IGNORE INTO sweep_roots (key, kind) '
                        "VALUES (?, 'upload')", ((key,) for key in new_keys))
                    db.executemany(
                        'INSERT OR IGNORE INTO sweep_reach (key) VALUES (?)',
                        ((key,) for key in new_keys))
                    db.executemany(
                        'INSERT OR IGNORE INTO sweep_frontier (key) '
                        'VALUES (?)', ((key,) for key in new_keys))

    def read_asset(self, key):
        """Return the bytes of a complete asset key, or ``None``."""
        self._require_assets()
        if not isinstance(key, str) or not key:
            raise ValueError('key must be a nonempty string')
        with self._mutex, closing(self._connect()) as db:
            row = db.execute('SELECT data FROM assets WHERE key=?',
                             (key,)).fetchone()
        return None if row is None else row[0]

    @staticmethod
    def _channel_key(key):
        """The channel name when ``key`` is a valid ``live/<channel>``."""
        if not isinstance(key, str) or not key.startswith(_LIVE_PREFIX):
            return None
        name = key[len(_LIVE_PREFIX):]
        if not _CHANNEL_NAME_RE.fullmatch(name):
            return None
        return name

    @staticmethod
    def _asset_dependencies(db, key):
        """The direct dependency keys of a stored asset, in header order."""
        row = db.execute('SELECT data FROM assets WHERE key=?',
                         (key,)).fetchone()
        if row is None:
            return None
        header = row[0][:row[0].find(b'\n')]
        if not header:
            return ()
        return tuple(header.decode('ascii').split(','))

    def _asset_closure(self, db, target):
        """Bounded reachability check used by channel writes.

        Raises :class:`AssetRejected` (``'missing_asset'`` or
        ``'capacity'``) if the target cannot be fully reached within 128
        distinct assets; otherwise returns the reachable key set.
        """
        seen = {target}
        stack = [target]
        while stack:
            current = stack.pop()
            deps = self._asset_dependencies(db, current)
            if deps is None:
                raise AssetRejected('missing_asset', current)
            for dep in deps:
                if dep in seen:
                    continue
                if len(seen) >= _MAX_REACHABLE_ASSETS:
                    raise AssetRejected('capacity')
                seen.add(dep)
                stack.append(dep)
        return seen

    def _check_channel_writes(self, db, writes):
        """Validate every ``live/<channel>`` write inside a write txn.

        Ordinary keys pass through untouched. Tenant and condition checks
        are handled first by the legacy paths, so this only runs after
        those would have succeeded.
        """
        live = {key: value for key, value in writes.items()
                if key.startswith(_LIVE_PREFIX)}
        if not live:
            return
        if len(live) > _MAX_CHANNEL_WRITES:
            raise AssetRejected('capacity')
        for key, value in live.items():
            if self._channel_key(key) is None or not isinstance(value, bytes):
                raise AssetRejected('invalid_record', key)
            if value:
                try:
                    target = value.decode('ascii')
                except UnicodeDecodeError:
                    raise AssetRejected('invalid_record', key) from None
                if self._parse_asset_key(target) is None:
                    raise AssetRejected('invalid_record', key)
        existing_live = {row[0] for row in db.execute(
            "SELECT key FROM records WHERE key GLOB ?",
            (_LIVE_PREFIX + '*',))}
        new_channels = sum(1 for key in live if key not in existing_live)
        if len(existing_live) + new_channels > _MAX_CHANNELS:
            raise AssetRejected('capacity')
        for key in sorted(live):
            target = live[key]
            if target:
                self._asset_closure(db, target.decode('ascii'))

    def read_channel_assets(self, channel, *, expected):
        """Deliver every asset currently reachable from one channel.

        The channel value is rechecked against ``expected`` in the same
        read, so a deployment that acts on a stale ``Replica`` selection
        gets :class:`AssetRejected` (``'channel_changed'``) instead of a
        mismatched asset set.
        """
        self._require_assets()
        if not isinstance(channel, str) \
                or _CHANNEL_NAME_RE.fullmatch(channel) is None:
            raise ValueError('channel must be 1-32 lowercase letters, digits '
                             'or hyphens, starting with a letter')
        if expected is not None and not isinstance(expected, bytes):
            raise ValueError('expected must be bytes, b"" or None')
        key = _LIVE_PREFIX + channel
        with self._mutex, closing(self._connect()) as db:
            row = db.execute('SELECT data FROM records WHERE key=?',
                             (key,)).fetchone()
            actual = None if row is None else row[0]
            if actual != expected:
                raise AssetRejected('channel_changed', key)
            if not actual:
                return ()
            # One consistent read: all rows below come from the same SQLite
            # snapshot as the channel check above.
            seen = {actual.decode('ascii')}
            stack = list(seen)
            while stack:
                current = stack.pop()
                deps = self._asset_dependencies(db, current)
                if deps is None:
                    # A live channel was checked at write time, so this is
                    # only reachable through catalog damage.
                    raise AssetRejected('missing_asset', current)
                for dep in deps:
                    if dep not in seen:
                        seen.add(dep)
                        stack.append(dep)
            rows = tuple(
                (asset_key, data)
                for asset_key, data in db.execute(
                    'SELECT key, data FROM assets WHERE key IN (%s)'
                    % ','.join('?' for _ in seen), tuple(seen))
                if asset_key in seen)
        return tuple(sorted(rows))

    # ------------------------------------------------------------------
    # Online reclamation of unreachable assets
    # ------------------------------------------------------------------
    def begin_asset_sweep(self):
        """Start a reclamation round without deleting anything."""
        self._require_assets()
        with self._mutex:
            if self._sweep is not None:
                raise ValueError('an asset sweep is already in progress')
            with closing(self._connect()) as db, db:
                # A new round rebuilds the protection set from durable state:
                # current channel pointers plus every live capture package's
                # roots. Scratch rows left by a finished round (or by a process
                # that died mid-round) must not shrink or stale-protect it.
                for name in ('sweep_roots', 'sweep_reach', 'sweep_frontier'):
                    db.execute('DROP TABLE IF EXISTS %s' % name)
                db.execute('CREATE TABLE sweep_roots ('
                           'key TEXT NOT NULL, kind TEXT NOT NULL, '
                           'PRIMARY KEY (key, kind))')
                db.execute('CREATE TABLE sweep_reach '
                           '(key TEXT PRIMARY KEY)')
                db.execute('CREATE TABLE sweep_frontier '
                           '(key TEXT PRIMARY KEY)')
                self._protect_release_roots(db)
            self._sweep = _SweepState()

    def _release_root_keys(self, db):
        """Distinct non-None channel roots pinned by live packages."""
        return [row[0] for row in db.execute(
            'SELECT DISTINCT rc.root FROM release_channels rc '
            'JOIN release_packages rp ON rp.name = rc.package '
            'WHERE rc.root IS NOT NULL ORDER BY rc.root')]

    def _protect_release_roots(self, db):
        """Register captured package roots as sweep protection roots."""
        roots = self._release_root_keys(db)
        if not roots:
            return
        db.executemany(
            "INSERT OR IGNORE INTO sweep_roots (key, kind) "
            "VALUES (?, 'release')", ((key,) for key in roots))
        db.executemany(
            'INSERT OR IGNORE INTO sweep_reach (key) VALUES (?)',
            ((key,) for key in roots))
        db.executemany(
            'INSERT OR IGNORE INTO sweep_frontier (key) VALUES (?)',
            ((key,) for key in roots))

    def _sync_release_roots(self, db):
        """Align ``sweep_roots`` release rows with the durable packages."""
        current = set(self._release_root_keys(db))
        stored = {row[0] for row in db.execute(
            "SELECT key FROM sweep_roots WHERE kind='release'")}
        added = current - stored
        if added:
            db.executemany(
                "INSERT OR IGNORE INTO sweep_roots (key, kind) "
                "VALUES (?, 'release')", ((key,) for key in added))
            db.executemany(
                'INSERT OR IGNORE INTO sweep_reach (key) VALUES (?)',
                ((key,) for key in added))
            db.executemany(
                'INSERT OR IGNORE INTO sweep_frontier (key) VALUES (?)',
                ((key,) for key in added))
        stale = stored - current
        if stale:
            db.executemany(
                "DELETE FROM sweep_roots WHERE kind='release' AND key=?",
                ((key,) for key in stale))

    def _rebuild_sweep_reach(self, db, sweep):
        """Rebuild reach/frontier from every current sweep root."""
        db.execute('DELETE FROM sweep_reach')
        db.execute('DELETE FROM sweep_frontier')
        db.execute('INSERT OR IGNORE INTO sweep_reach (key) '
                   'SELECT key FROM sweep_roots')
        db.execute('INSERT OR IGNORE INTO sweep_frontier (key) '
                   'SELECT key FROM sweep_roots')
        sweep.watermark = ''

    def _reconcile_sweep_roots(self, db, sweep):
        """Make ``sweep_roots`` match current channels and upload roots.

        Channel roots are read from ``records`` every step; upload roots
        are appended by :meth:`put_assets`. Removing a channel root shrinks
        the protection set and therefore forces a full rebuild.
        """
        # Channel values are stored as BLOBs; normalize to the TEXT key
        # space used by the catalog and the scratch tables.
        current = tuple(row[0].decode('ascii') for row in db.execute(
            "SELECT data FROM records WHERE key GLOB ? "
            "AND length(data) > 0",
            (_LIVE_PREFIX + '*',)))
        stored_channel = tuple(row[0] for row in db.execute(
            "SELECT key FROM sweep_roots WHERE kind='channel'"))
        current_set = set(current)
        removed = set(stored_channel) - current_set
        added = current_set - set(stored_channel)
        if removed:
            db.execute("DELETE FROM sweep_roots WHERE kind='channel'")
            db.executemany(
                "INSERT OR IGNORE INTO sweep_roots (key, kind) "
                "VALUES (?, 'channel')",
                ((key,) for key in current_set))
            db.execute('DELETE FROM sweep_reach')
            db.execute('DELETE FROM sweep_frontier')
            db.executemany('INSERT OR IGNORE INTO sweep_reach (key) '
                           'VALUES (?)',
                           ((row[0],) for row in db.execute(
                               'SELECT key FROM sweep_roots')))
            db.executemany('INSERT OR IGNORE INTO sweep_frontier (key) '
                           'VALUES (?)',
                           ((row[0],) for row in db.execute(
                               'SELECT key FROM sweep_roots')))
            # Re-enumerate from the start: assets already passed may have
            # lost their only protection.
            sweep.watermark = ''
        elif added:
            db.executemany(
                "INSERT OR IGNORE INTO sweep_roots (key, kind) "
                "VALUES (?, 'channel')", ((key,) for key in added))
            db.executemany('INSERT OR IGNORE INTO sweep_reach (key) '
                           'VALUES (?)', ((key,) for key in added))
            db.executemany('INSERT OR IGNORE INTO sweep_frontier (key) '
                           'VALUES (?)', ((key,) for key in added))
        # Captures and drops (including from another handle/process) stay
        # reflected in the protection set of the running round.
        self._sync_release_roots(db)

    def sweep_assets(self, *, limit=32):
        """Advance one reclamation step; return ``(done, removed)``.

        Each step is an independent SQLite transaction and processes at
        most ``limit`` work items, deleting at most ``limit`` assets. No
        read or write lock is held between steps, so uploads and channel
        switches may interleave normally.
        """
        self._require_assets()
        if not _is_int(limit) or not 1 <= limit <= _MAX_ASSET_BATCH:
            raise ValueError('limit must be an integer between 1 and 32')
        with self._mutex:
            sweep = self._sweep
            if sweep is None:
                raise ValueError('call begin_asset_sweep first')
            budget = limit
            removed = []
            new_watermark = sweep.watermark
            finished = False
            with self._write_transaction() as db:
                db.execute('CREATE TABLE IF NOT EXISTS sweep_roots ('
                           'key TEXT NOT NULL, kind TEXT NOT NULL, '
                           'PRIMARY KEY (key, kind))')
                db.execute('CREATE TABLE IF NOT EXISTS sweep_reach '
                           '(key TEXT PRIMARY KEY)')
                db.execute('CREATE TABLE IF NOT EXISTS sweep_frontier '
                           '(key TEXT PRIMARY KEY)')
                self._reconcile_sweep_roots(db, sweep)
                # Expand the protected reach set by at most ``budget``
                # nodes this step. Each expansion is an indexed point
                # lookup, so a step never scans the catalog.
                while budget > 0:
                    rows = db.execute(
                        'SELECT key FROM sweep_frontier ORDER BY key '
                        'LIMIT ?', (budget,)).fetchall()
                    if not rows:
                        break
                    for (node,) in rows:
                        db.execute('DELETE FROM sweep_frontier WHERE key=?',
                                   (node,))
                        deps = self._asset_dependencies(db, node)
                        if deps is None:
                            # A path only continues through existing
                            # assets; a missing dependency is skipped.
                            continue
                        for dep in deps:
                            if db.execute(
                                    'SELECT 1 FROM sweep_reach WHERE key=?',
                                    (dep,)).fetchone() is None \
                                    and db.execute(
                                    'SELECT 1 FROM assets WHERE key=?',
                                    (dep,)).fetchone() is not None:
                                db.execute(
                                    'INSERT OR IGNORE INTO sweep_reach '
                                    '(key) VALUES (?)', (dep,))
                                db.execute(
                                    'INSERT OR IGNORE INTO sweep_frontier '
                                    '(key) VALUES (?)', (dep,))
                        budget -= 1
                if budget > 0 and db.execute(
                        'SELECT 1 FROM sweep_frontier LIMIT 1').fetchone() \
                        is None:
                    # The protected set is complete for this step's view.
                    # Enumerate catalog assets in key order and delete the
                    # ones no protected root can reach.
                    candidates = db.execute(
                        'SELECT a.key FROM assets a WHERE a.key > ? '
                        'ORDER BY a.key LIMIT ?',
                        (sweep.watermark, budget)).fetchall()
                    for (asset_key,) in candidates:
                        new_watermark = asset_key
                        if db.execute(
                                'SELECT 1 FROM sweep_reach WHERE key=?',
                                (asset_key,)).fetchone() is None:
                            db.execute('DELETE FROM assets WHERE key=?',
                                       (asset_key,))
                            db.execute('DELETE FROM sweep_roots WHERE key=?',
                                       (asset_key,))
                            removed.append(asset_key)
                    if len(candidates) < budget:
                        finished = True
            # State advances only after the transaction durably commits; a
            # real sqlite3 error rolls back everything and leaves this
            # Store ready to retry the same step.
            sweep.watermark = new_watermark
            if finished:
                self._sweep = None
            return finished, tuple(sorted(removed))

    # ------------------------------------------------------------------
    # Offline release capture and paginated export
    # ------------------------------------------------------------------
    @staticmethod
    def _check_release_name(name):
        if not isinstance(name, str) \
                or _CHANNEL_NAME_RE.fullmatch(name) is None:
            raise ValueError(
                'release name must be 1-32 lowercase letters, digits or '
                'hyphens, starting with a letter')

    @staticmethod
    def _check_release_channels(channels):
        if not isinstance(channels, (list, tuple)) \
                or isinstance(channels, str):
            raise ValueError('channels must be a list or tuple of channel names')
        if not 1 <= len(channels) <= _MAX_RELEASE_CHANNELS:
            raise ValueError('channels must contain 1 to %d names'
                             % _MAX_RELEASE_CHANNELS)
        seen = set()
        frozen = []
        for channel in channels:
            if not isinstance(channel, str) \
                    or _CHANNEL_NAME_RE.fullmatch(channel) is None:
                raise ValueError('invalid channel name: %r' % (channel,))
            if channel in seen:
                raise ValueError('channels must be distinct: %r' % (channel,))
            seen.add(channel)
            frozen.append(channel)
        return tuple(frozen)

    def capture_release(self, name, channels):
        """Pin one committed moment of ``channels`` into a transfer package.

        The package records the production revision, each selected channel's
        root asset key (``None`` for unset/cleared channels) and the
        key-sorted ``(key, size)`` list of the union of every reachable
        asset. Bytes are not copied into Python: pages read them from the
        catalog in page-sized queries, and the package roots keep the
        closure protected from online reclamation until :meth:`drop_release`.
        The production records and revision are never modified.
        """
        self._require_assets()
        self._check_release_name(name)
        frozen_channels = self._check_release_channels(channels)
        with self._mutex:
            with self._write_transaction() as db:
                if db.execute(
                        'SELECT 1 FROM release_packages WHERE name=?',
                        (name,)).fetchone() is not None:
                    raise ValueError('a release named %r already exists'
                                     % (name,))
                package_count = db.execute(
                    'SELECT COUNT(*) FROM release_packages').fetchone()[0]
                if package_count >= _MAX_RELEASES:
                    raise DeploymentRejected('capacity')
                revision = db.execute(
                    "SELECT value FROM meta WHERE key='revision'").fetchone()[0]
                selections = {}
                roots = []
                for channel in frozen_channels:
                    row = db.execute(
                        'SELECT data FROM records WHERE key=?',
                        (_LIVE_PREFIX + channel,)).fetchone()
                    if row is None or not row[0]:
                        selections[channel] = None
                        continue
                    try:
                        root = row[0].decode('ascii')
                    except UnicodeDecodeError:
                        raise AssetRejected(
                            'invalid_record', _LIVE_PREFIX + channel) from None
                    if self._parse_asset_key(root) is None:
                        raise AssetRejected(
                            'invalid_record', _LIVE_PREFIX + channel)
                    selections[channel] = root
                    roots.append(root)
                reachable = set()
                for root in roots:
                    # Uses the same bounded closure check as channel commits;
                    # a genuinely missing dependency keeps its AssetRejected.
                    reachable |= self._asset_closure(db, root)
                if len(reachable) > _MAX_RELEASE_ASSETS:
                    raise DeploymentRejected('capacity')
                placeholders = ','.join('?' for _ in reachable)
                sized = tuple(
                    (key, size) for key, size in db.execute(
                        'SELECT key, length(data) FROM assets '
                        'WHERE key IN (%s) ORDER BY key' % placeholders,
                        tuple(reachable)))
                if len(sized) != len(reachable):
                    missing = next(iter(reachable - {k for k, _ in sized}))
                    raise AssetRejected('missing_asset', missing)
                db.execute('INSERT INTO release_packages (name, revision) '
                           'VALUES (?,?)', (name, revision))
                db.executemany(
                    'INSERT INTO release_channels (package, channel, root) '
                    'VALUES (?,?,?)',
                    ((name, channel, selections[channel])
                     for channel in frozen_channels))
                db.executemany(
                    'INSERT INTO release_assets (package, key, ordinal, size) '
                    'VALUES (?,?,?,?)',
                    ((name, key, ordinal, size)
                     for ordinal, (key, size) in enumerate(sized)))
                if self._sweep is not None:
                    # A round running in this Store must immediately protect
                    # the new package's roots.
                    self._protect_release_roots(db)
            # Build a fresh manifest the caller may mutate freely.
            return {
                'revision': revision,
                'channels': dict(selections),
                'assets': tuple(sized),
            }

    def release_manifest(self, name):
        """Return an independent copy of a captured release manifest."""
        self._require_assets()
        self._check_release_name(name)
        with closing(self._connect()) as db:
            package = db.execute(
                'SELECT revision FROM release_packages WHERE name=?',
                (name,)).fetchone()
            if package is None:
                raise KeyError(name)
            revision = package[0]
            channels = {
                channel: root
                for channel, root in db.execute(
                    'SELECT channel, root FROM release_channels '
                    'WHERE package=? ORDER BY rowid', (name,))
            }
            assets = tuple(
                (key, size) for key, size in db.execute(
                    'SELECT key, size FROM release_assets '
                    'WHERE package=? ORDER BY ordinal', (name,)))
        return {'revision': revision, 'channels': channels, 'assets': assets}

    def read_release_page(self, name, *, offset=0, limit=32):
        """Read one key-ordered page of ``(key, bytes)`` from a package.

        Pages are served by page-sized SQL queries against the immutable
        catalog through the package's pinned key order, so the Python working
        set never contains the whole package and any handle can resume from
        any legal offset.
        """
        self._require_assets()
        self._check_release_name(name)
        if not _is_int(offset) or offset < 0:
            raise ValueError('offset must be a non-negative integer')
        if not _is_int(limit) or not 1 <= limit <= _RELEASE_PAGE_LIMIT:
            raise ValueError('limit must be an integer between 1 and 32')
        with self._mutex, closing(self._connect()) as db:
            if db.execute('SELECT 1 FROM release_packages WHERE name=?',
                           (name,)).fetchone() is None:
                raise KeyError(name)
            total = db.execute(
                'SELECT COUNT(*) FROM release_assets WHERE package=?',
                (name,)).fetchone()[0]
            if offset > total:
                raise ValueError('offset is past the end of release %r' % name)
            page = tuple(
                (key, data) for key, data in db.execute(
                    'SELECT a.key, a.data FROM release_assets ra '
                    'JOIN assets a ON a.key = ra.key '
                    'WHERE ra.package=? ORDER BY ra.ordinal '
                    'LIMIT ? OFFSET ?',
                    (name, limit, offset)))
        done = offset + len(page) >= total
        return page, done

    def drop_release(self, name):
        """Delete a package and end its protection of catalog assets."""
        self._require_assets()
        self._check_release_name(name)
        with self._mutex:
            with self._write_transaction() as db:
                if db.execute('SELECT 1 FROM release_packages WHERE name=?',
                              (name,)).fetchone() is None:
                    raise KeyError(name)
                db.execute('DELETE FROM release_assets WHERE package=?',
                           (name,))
                db.execute('DELETE FROM release_channels WHERE package=?',
                           (name,))
                db.execute('DELETE FROM release_packages WHERE name=?',
                           (name,))
                # Release this package's sweep pinning where scratch tables
                # exist (a reopened Store drops them at construction).
                tables = {row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                if 'sweep_roots' in tables:
                    self._sync_release_roots(db)
                    if self._sweep is not None:
                        self._rebuild_sweep_reach(db, self._sweep)


    @contextmanager
    def _write_transaction(self):
        """A write-locked transaction whose reads see the same state it writes.

        ``BEGIN IMMEDIATE`` takes the file's write lock up front, so a tenant
        authorization read and the rows written after it cannot straddle a
        concurrent handoff by another process.
        """
        db = self._connect_immediate()
        try:
            db.execute('BEGIN IMMEDIATE')
            try:
                yield db
            except BaseException:
                db.rollback()
                raise
            db.commit()
        finally:
            db.close()

    def _record_revision(self, db, writes):
        """Insert the change log inside the caller's open transaction."""
        if not writes:
            return None
        # Read the persisted revision inside the writing transaction so an
        # instance kept open across a handoff by another process still
        # allocates a fresh, non-conflicting revision number.
        stored = db.execute(
            "SELECT value FROM meta WHERE key='revision'").fetchone()[0]
        revision = max(self._revision, stored) + 1
        db.execute("UPDATE meta SET value=? WHERE key='revision'", (revision,))
        db.execute('INSERT INTO revisions VALUES (?,?)',
                   (revision, len(writes)))
        db.executemany(
            'INSERT INTO changes (revision, key, data) VALUES (?,?,?)',
            [(revision, key, value) for key, value in writes.items()])
        db.execute('DELETE FROM changes WHERE revision <= ?',
                   (revision - self._retained,))
        return revision

    # ------------------------------------------------------------------
    # Change log and snapshots
    # ------------------------------------------------------------------
    def read_change(self, after, *, offset=0, limit=32):
        if not _is_int(after) or after < 0:
            raise ValueError('after must be a non-negative integer')
        if not _is_int(offset) or offset < 0:
            raise ValueError('offset must be a non-negative integer')
        if not _is_int(limit) or not 1 <= limit <= _MAX_BATCH_KEYS:
            raise ValueError('limit must be an integer between 1 and 32')
        with self._mutex, closing(self._connect()) as db:
            current = self._revision
            if after > current:
                raise ValueError('after is greater than the current revision')
            if after == current:
                if offset != 0:
                    raise ValueError('non-zero offset without a later revision')
                return None
            target = after + 1
            oldest_row = db.execute(
                'SELECT MIN(revision) FROM changes').fetchone()
            oldest = oldest_row[0] if oldest_row[0] is not None else current + 1
            # Gap detection wins over the per-revision row-count checks.
            if target < oldest:
                raise ChangeGap(after, oldest)
            nrows = db.execute(
                'SELECT nrows FROM revisions WHERE revision=?',
                (target,)).fetchone()[0]
            if offset >= nrows:
                raise ValueError('offset is past the end of revision %d' % target)
            rows = tuple(
                (key, data) for key, data in db.execute(
                    'SELECT key, data FROM changes WHERE revision=? '
                    'ORDER BY key LIMIT ? OFFSET ?',
                    (target, limit, offset)))
            done = offset + len(rows) >= nrows
            return target, rows, done

    def open_snapshot(self):
        with self._mutex:
            if self._snapshot_active:
                raise SnapshotBusy('a snapshot is already open')
            with closing(self._connect()) as db, db:
                db.execute('DROP TABLE IF EXISTS snapshot_rows')
                db.execute('CREATE TABLE snapshot_rows '
                           '(key TEXT PRIMARY KEY, data BLOB NOT NULL)')
                db.execute('INSERT INTO snapshot_rows (key, data) '
                           'SELECT key, data FROM records')
                total = db.execute(
                    'SELECT COUNT(*) FROM snapshot_rows').fetchone()[0]
            snapshot = _Snapshot(self, self._revision, total)
            self._snapshot_active = True
            return snapshot

    # ------------------------------------------------------------------
    # Trial-run (fork) branches and their promotion
    # ------------------------------------------------------------------
    def _init_branches(self, db):
        """Create the branch tables once; branches outlive any process."""
        db.execute('CREATE TABLE IF NOT EXISTS branches ('
                   'name TEXT PRIMARY KEY, revision INTEGER NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS branch_keys ('
                   'name TEXT NOT NULL, key TEXT NOT NULL, '
                   'baseline BLOB, PRIMARY KEY (name, key))')
        db.execute('CREATE TABLE IF NOT EXISTS branch_drafts ('
                   'name TEXT NOT NULL, key TEXT NOT NULL, '
                   'data BLOB NOT NULL, PRIMARY KEY (name, key))')

    @staticmethod
    def _check_branch_name(name):
        if not isinstance(name, str) or _BRANCH_NAME_RE.fullmatch(name) is None:
            raise ValueError(
                'branch name must be 1-32 lowercase letters, digits or '
                'hyphens, starting with a letter')

    @staticmethod
    def _freeze_branch_keys(keys, maximum):
        """Validate a unique ``keys`` list/tuple of 1-``maximum`` entries."""
        if not isinstance(keys, (list, tuple)) or isinstance(keys, str):
            raise ValueError('keys must be a list or tuple')
        if not 1 <= len(keys) <= maximum:
            raise ValueError('keys must contain 1 to %d entries' % maximum)
        seen = set()
        frozen = []
        for key in keys:
            Store._check_key(key)
            if key in seen:
                raise ValueError('keys must be unique')
            seen.add(key)
            frozen.append(key)
        return tuple(frozen)

    def fork_branch(self, name, keys):
        """Pin ``keys`` at one committed revision and start a trial branch.

        Missing selected keys are pinned as ``None`` (absent); an empty byte
        value is a real pinned value. The pinned bytes are copied wholly
        inside SQLite so the Python working set stays page-sized. Returns
        the pinned revision.
        """
        self._check_branch_name(name)
        frozen = self._freeze_branch_keys(keys, _MAX_BRANCH_KEYS)
        with self._mutex:
            with self._write_transaction() as db:
                if db.execute('SELECT 1 FROM branches WHERE name=?',
                              (name,)).fetchone() is not None:
                    raise ValueError('a branch named %r already exists' % name)
                count = db.execute('SELECT COUNT(*) FROM branches').fetchone()[0]
                if count >= _MAX_BRANCHES:
                    raise ValueError('at most %d branches may be active'
                                     % _MAX_BRANCHES)
                placeholders = ','.join('?' for _ in frozen)
                oversized = db.execute(
                    'SELECT key FROM records WHERE key IN (%s) '
                    'AND length(data) > ? LIMIT 1' % placeholders,
                    (*frozen, _MAX_VALUE_BYTES)).fetchone()
                if oversized is not None:
                    raise ValueError(
                        'selected key %r already holds more than 64 KiB'
                        % oversized[0])
                revision = db.execute(
                    "SELECT value FROM meta WHERE key='revision'").fetchone()[0]
                db.execute('INSERT INTO branches VALUES (?,?)', (name, revision))
                # Copy each existing value inside SQLite; absent keys stay
                # NULL and are then filled in explicitly.
                for key in frozen:
                    db.execute(
                        'INSERT INTO branch_keys (name, key, baseline) '
                        'SELECT ?, key, data FROM records WHERE key=?',
                        (name, key))
                pinned = {row[0] for row in db.execute(
                    'SELECT key FROM branch_keys WHERE name=? '
                    'AND key IN (%s)' % placeholders, (name, *frozen))}
                for key in frozen:
                    if key not in pinned:
                        db.execute(
                            'INSERT INTO branch_keys (name, key, baseline) '
                            'VALUES (?,?,NULL)', (name, key))
            return revision

    def edit_branch(self, name, writes):
        """Atomically replace the proposals named in ``writes``.

        ``None`` clears a proposal; ``bytes`` proposes that value. Every key
        must already be selected by the branch. A rejected edit changes
        nothing.
        """
        self._check_branch_name(name)
        if not isinstance(writes, dict) or not 1 <= len(writes) <= _MAX_BRANCH_DRAFTS:
            raise ValueError('writes must be a mapping with 1 to 32 keys')
        frozen = {}
        total = 0
        for key, value in writes.items():
            self._check_key(key)
            if value is not None and not isinstance(value, bytes):
                raise ValueError('branch writes must be bytes or None')
            if isinstance(value, bytes):
                if len(value) > _MAX_VALUE_BYTES:
                    raise ValueError('each proposed value must be at most 64 KiB')
                total += len(value)
            frozen[key] = value
        if total > _MAX_BRANCH_DRAFT_BYTES:
            raise ValueError('all proposed values together must be at most 256 KiB')
        with self._mutex:
            with self._write_transaction() as db:
                row = db.execute('SELECT 1 FROM branches WHERE name=?',
                                 (name,)).fetchone()
                if row is None:
                    raise KeyError(name)
                selected = {r[0] for r in db.execute(
                    'SELECT key FROM branch_keys WHERE name=?', (name,))}
                for key in frozen:
                    if key not in selected:
                        raise ValueError('key %r is not selected by branch %r'
                                         % (key, name))
                # Size the post-edit draft set from lengths only, so a branch
                # full of large proposals never has to be materialized.
                changed = tuple(frozen)
                existing = dict(db.execute(
                    'SELECT key, length(data) FROM branch_drafts '
                    'WHERE name=? AND key IN (%s)'
                    % ','.join('?' for _ in changed), (name, *changed)))
                count, total = db.execute(
                    'SELECT COUNT(*), COALESCE(SUM(length(data)), 0) '
                    'FROM branch_drafts WHERE name=?', (name,)).fetchone()
                for key, value in frozen.items():
                    if key in existing:
                        count -= 1
                        total -= existing[key]
                    if value is not None:
                        count += 1
                        total += len(value)
                if count > _MAX_BRANCH_DRAFTS:
                    raise ValueError(
                        'a branch may hold at most %d proposals'
                        % _MAX_BRANCH_DRAFTS)
                if total > _MAX_BRANCH_DRAFT_BYTES:
                    raise ValueError(
                        'branch proposals may total at most 256 KiB')
                for key, value in frozen.items():
                    if value is None:
                        db.execute(
                            'DELETE FROM branch_drafts WHERE name=? AND key=?',
                            (name, key))
                    else:
                        db.execute(
                            'INSERT INTO branch_drafts (name, key, data) '
                            'VALUES (?,?,?) ON CONFLICT(name, key) '
                            'DO UPDATE SET data=excluded.data',
                            (name, key, value))

    def read_branch(self, name, keys):
        """Return ``(baseline_revision, values)`` from the trial view.

        A proposal shadows the pinned baseline byte; the baseline never
        follows later production writes, trimming or tenant handoffs.
        """
        self._check_branch_name(name)
        frozen = self._freeze_branch_keys(keys, _MAX_BATCH_KEYS)
        with self._mutex, closing(self._connect()) as db:
            row = db.execute('SELECT revision FROM branches WHERE name=?',
                             (name,)).fetchone()
            if row is None:
                raise KeyError(name)
            revision = row[0]
            selected = {r[0] for r in db.execute(
                'SELECT key FROM branch_keys WHERE name=? AND key IN (%s)'
                % ','.join('?' for _ in frozen), (name, *frozen))}
            for key in frozen:
                if key not in selected:
                    raise ValueError('key %r is not selected by branch %r'
                                     % (key, name))
            placeholders = ','.join('?' for _ in frozen)
            drafts = dict(db.execute(
                'SELECT key, data FROM branch_drafts '
                'WHERE name=? AND key IN (%s)' % placeholders,
                (name, *frozen)))
            # Only the keys without a proposal need their pinned bytes.
            pending = tuple(key for key in frozen if key not in drafts)
            pinned = {}
            if pending:
                pinned = dict(db.execute(
                    'SELECT key, baseline FROM branch_keys '
                    'WHERE name=? AND key IN (%s)'
                    % ','.join('?' for _ in pending),
                    (name, *pending)))
        values = {}
        for key in frozen:
            values[key] = drafts[key] if key in drafts else pinned.get(key)
        return revision, values

    def drop_branch(self, name):
        """Forget a branch, its pinned baseline and its drafts."""
        self._check_branch_name(name)
        with self._mutex:
            with self._write_transaction() as db:
                if db.execute('SELECT 1 FROM branches WHERE name=?',
                              (name,)).fetchone() is None:
                    raise KeyError(name)
                db.execute('DELETE FROM branch_drafts WHERE name=?', (name,))
                db.execute('DELETE FROM branch_keys WHERE name=?', (name,))
                db.execute('DELETE FROM branches WHERE name=?', (name,))

    def _branch_blocked_key(self, writes):
        """First (Python order) actual write key busy in this Store."""
        protected = self._protected_keys()
        for key in sorted(writes):
            if key in self._owners or key in protected:
                return key
        return None

    def promote_branch(self, name):
        """Merge a branch's effective proposals into production atomically.

        Only a proposal whose current production value still equals its
        pinned baseline (and which actually changes that value) is written.
        Keys production already matches are skipped; a three-way divergence
        raises :class:`BranchRejected` ``'conflict'``. Tenant authorization,
        busy-key protection and enabled catalog checks run just before the
        write, and the single new production revision is recorded in the
        same SQLite transaction. On success the branch is closed; ``None``
        means there was nothing to write and no revision was produced.
        """
        self._check_branch_name(name)
        with self._mutex:
            with self._write_transaction() as db:
                if db.execute('SELECT 1 FROM branches WHERE name=?',
                              (name,)).fetchone() is None:
                    raise KeyError(name)
                drafts = dict(db.execute(
                    'SELECT key, data FROM branch_drafts WHERE name=?',
                    (name,)))
                if not drafts:
                    self._forget_branch(db, name)
                    return None
                writes = {}
                for key in sorted(drafts):
                    proposed = drafts[key]
                    baseline = db.execute(
                        'SELECT baseline FROM branch_keys '
                        'WHERE name=? AND key=?', (name, key)).fetchone()[0]
                    if proposed == baseline:
                        # The trial did not intend to change this key, so a
                        # production change to it is preserved.
                        continue
                    actual_proposed, actual_baseline = db.execute(
                        'SELECT (SELECT data FROM records WHERE key=?) IS ?, '
                        '(SELECT data FROM records WHERE key=?) IS ?',
                        (key, proposed, key, baseline)).fetchone()
                    if actual_proposed:
                        # Production already holds the proposed bytes.
                        continue
                    if not actual_baseline:
                        raise BranchRejected('conflict', key)
                    writes[key] = proposed
                if writes:
                    tenant = self._denied_tenant(writes, db)
                    if tenant is not None:
                        raise NamespaceDenied(tenant)
                    blocked = self._branch_blocked_key(writes)
                    if blocked is not None:
                        raise BranchRejected('write_busy', blocked)
                    if self._assets_enabled:
                        self._check_channel_writes(db, writes)
                    db.executemany(_UPSERT, writes.items())
                    revision = self._record_revision(db, writes)
                else:
                    revision = None
                self._forget_branch(db, name)
            if revision is not None:
                self._revision = revision
            return revision

    @staticmethod
    def _forget_branch(db, name):
        db.execute('DELETE FROM branch_drafts WHERE name=?', (name,))
        db.execute('DELETE FROM branch_keys WHERE name=?', (name,))
        db.execute('DELETE FROM branches WHERE name=?', (name,))

    # ------------------------------------------------------------------
    # Legacy transaction registry and key locks
    # ------------------------------------------------------------------
    def begin(self):
        with self._mutex:
            identity = self._next_id
            self._next_id += 1
            self._open[identity] = Transaction()
            return identity

    def _get(self, identity):
        if identity in self._victims:
            raise DeadlockVictim(identity)
        return self._open[identity]

    def _release(self, identity):
        tx = self._open.pop(identity)
        for key in tx.writes:
            del self._owners[key]

    def _cycle_from(self, identity):
        path = [identity]
        target = self._owners.get(self._open[identity].waiting)
        while target is not None and target != identity:
            path.append(target)
            target = self._owners.get(self._open[target].waiting)
        return path if target == identity else ()

    # ------------------------------------------------------------------
    # Conditional batch registration
    # ------------------------------------------------------------------
    @staticmethod
    def _check_key(key):
        if not isinstance(key, str) or not key:
            raise ValueError('batch keys must be nonempty strings')
        if len(key.encode('utf-8')) > _MAX_KEY_BYTES:
            raise ValueError('batch keys must be at most 256 UTF-8 bytes')

    def _validate_batch_inputs(self, writes, expect):
        if not isinstance(writes, dict) or not (1 <= len(writes) <= _MAX_BATCH_KEYS):
            raise ValueError('writes must be a mapping with 1 to 32 keys')
        if expect is None:
            expect = {}
        if not isinstance(expect, dict) or len(expect) > _MAX_BATCH_KEYS:
            raise ValueError('expect must be a mapping with at most 32 keys or None')
        frozen_writes, frozen_expect = {}, {}
        total = 0
        for key, value in writes.items():
            self._check_key(key)
            if not isinstance(value, bytes):
                raise ValueError('write values must be bytes')
            if len(value) > _MAX_VALUE_BYTES:
                raise ValueError('each byte value must be at most 64 KiB')
            total += len(value)
            frozen_writes[key] = value
        for key, value in expect.items():
            self._check_key(key)
            if value is not None and not isinstance(value, bytes):
                raise ValueError('expect values must be bytes or None')
            if isinstance(value, bytes):
                if len(value) > _MAX_VALUE_BYTES:
                    raise ValueError('each byte value must be at most 64 KiB')
                total += len(value)
            frozen_expect[key] = value
        if total > _MAX_BATCH_TOTAL_BYTES:
            raise ValueError('all byte values together must be at most 256 KiB')
        return frozen_writes, frozen_expect

    def submit_batch(self, writes, *, expect=None):
        frozen_writes, frozen_expect = self._validate_batch_inputs(writes, expect)
        with self._mutex:
            if len(self._batches) >= _MAX_LIVE_BATCHES:
                raise BatchFull('at most %d batches may be registered at once' % _MAX_LIVE_BATCHES)
            ticket = self._next_ticket
            self._next_ticket += 1
            self._batches[ticket] = _Batch(ticket, frozen_writes, frozen_expect)
            return ticket

    def resume_batch(self, ticket):
        with self._mutex:
            batch = self._batches.get(ticket)
            if batch is None:
                raise KeyError(ticket)
            if not batch.paused:
                raise ValueError('batch %d is not paused' % ticket)
            batch.paused = False

    def cancel_batch(self, ticket):
        with self._mutex:
            if ticket not in self._batches:
                raise KeyError(ticket)
            del self._batches[ticket]

    # ------------------------------------------------------------------
    # Batch eligibility and protection
    # ------------------------------------------------------------------
    def _protected_keys(self):
        protected = set()
        for batch in self._batches.values():
            protected.update(batch.writes)
            protected.update(batch.expect)
        return protected

    def _protection_chain(self):
        """Old transactions allowed to take idle protected keys.

        Starts from the actual old holders of every key a batch needs, then
        walks the waits-for edges (the key each old transaction is retrying
        and its current holder) to the head of each chain.
        """
        exempt = set()
        for batch in self._batches.values():
            for key in batch.writes:
                owner = self._owners.get(key)
                if owner is not None:
                    exempt.add(owner)
            for key in batch.expect:
                owner = self._owners.get(key)
                if owner is not None:
                    exempt.add(owner)
        frontier = list(exempt)
        while frontier:
            current = frontier.pop()
            tx = self._open.get(current)
            if tx is None or tx.waiting is None:
                continue
            owner = self._owners.get(tx.waiting)
            if owner is not None and owner not in exempt:
                exempt.add(owner)
                frontier.append(owner)
        return exempt

    def _blocked_by_earlier(self, batch):
        keys = set(batch.writes) | set(batch.expect)
        for earlier in self._batches.values():
            if earlier.ticket >= batch.ticket:
                break
            earlier_keys = set(earlier.writes) | set(earlier.expect)
            for shared in keys & earlier_keys:
                if shared in batch.writes or shared in earlier.writes:
                    return True
        return False

    def _next_attemptable(self):
        for batch in self._batches.values():
            if batch.paused:
                continue
            required = set(batch.writes) | set(batch.expect)
            if any(key in self._owners for key in required):
                continue
            if self._blocked_by_earlier(batch):
                continue
            return batch
        return None

    def _verify_expect(self, db, batch):
        if not batch.expect:
            return
        placeholders = ','.join('?' for _ in batch.expect)
        rows = dict(db.execute(
            'SELECT key, data FROM records WHERE key IN (%s)' % placeholders,
            tuple(batch.expect)))
        for key in sorted(batch.expect):
            actual = rows.get(key)
            if actual != batch.expect[key]:
                raise BatchMismatch(batch.ticket, key, batch.expect[key], actual)

    def advance_batch(self):
        with self._mutex:
            batch = self._next_attemptable()
            if batch is None:
                return None
            # Ownership is checked under the write lock against the database
            # this attempt will commit to, so a handoff made since registration
            # still binds it and cannot interleave between check and write.
            try:
                with self._write_transaction() as db:
                    tenant = self._denied_tenant(
                        set(batch.writes) | set(batch.expect), db,
                        for_conditions=True)
                    if tenant is not None:
                        raise NamespaceDenied(tenant)
                    self._verify_expect(db, batch)
                    if self._assets_enabled:
                        self._check_channel_writes(db, batch.writes)
                    db.executemany(_UPSERT, batch.writes.items())
                    revision = self._record_revision(db, batch.writes)
            except NamespaceDenied:
                # The denied ticket terminates and releases its protection.
                self._batches.pop(batch.ticket, None)
                raise
            except BatchMismatch:
                self._batches.pop(batch.ticket, None)
                raise
            except AssetRejected:
                # The channel set was invalid or incomplete; nothing was
                # written and the ticket terminates like a mismatch.
                self._batches.pop(batch.ticket, None)
                raise
            except sqlite3.Error:
                # The ticket keeps its place and its key protection; no rows
                # were written because the SQLite transaction rolled back.
                batch.paused = True
                raise
            self._batches.pop(batch.ticket, None)
            if revision is not None:
                self._revision = revision
            return batch.ticket

    # ------------------------------------------------------------------
    # Legacy application transactions
    # ------------------------------------------------------------------
    def write(self, identity, key, value):
        if not isinstance(key, str) or not key or not isinstance(value, bytes):
            raise ValueError('expected nonempty key and bytes')
        with self._mutex:
            tx = self._get(identity)
            if tx.waiting is not None and tx.waiting != key:
                raise ValueError('retry the pending key before writing another')
            tx.waiting = None
            victim = None
            if self._owners.get(key) not in (None, identity):
                tx.waiting = key
                cycle = self._cycle_from(identity)
                if not cycle:
                    return WriteResult(False)
                victim = max(cycle)
                self._release(victim)
                self._victims.add(victim)
                if identity == victim or key in self._owners:
                    return WriteResult(False, victim)
                tx.waiting = None
            # Batch protection only guards idle keys: a transaction that
            # already holds the key may always restage it, and the old
            # transactions on a live blocker chain are exempt.
            if (key not in tx.writes
                    and key in self._protected_keys()
                    and identity not in self._protection_chain()):
                tx.waiting = key
                return WriteResult(False, victim)
            self._owners[key] = identity
            tx.writes[key] = value
            return WriteResult(True, victim)

    def commit(self, identity):
        with self._mutex:
            tx = self._get(identity)
            if tx.waiting is not None:
                raise ValueError('transaction still has a pending key')
            with self._write_transaction() as db:
                # Read persisted ownership under the write lock: a handoff
                # made since this transaction staged its bytes still rejects
                # the whole set, and a single foreign key is enough.
                tenant = self._denied_tenant(tx.writes, db)
                if tenant is not None:
                    raise NamespaceDenied(tenant)
                if self._assets_enabled:
                    self._check_channel_writes(db, tx.writes)
                db.executemany(_UPSERT, tx.writes.items())
                revision = self._record_revision(db, tx.writes)
            self._release(identity)
            if revision is not None:
                self._revision = revision

    def abort(self, identity):
        with self._mutex:
            if identity in self._victims:
                # Explicit acknowledgment releases the retained victim outcome.
                self._victims.remove(identity)
            else:
                self._release(identity)

    def committed(self):
        with closing(self._connect()) as db:
            return tuple(db.execute('SELECT key, data FROM records ORDER BY key'))

    # ------------------------------------------------------------------
    # Tenant handoff between two stores on different SQLite files
    # ------------------------------------------------------------------
    @staticmethod
    def _file_identity(path):
        """Stable identity of ``path`` for persisted handoff bookkeeping."""
        import os
        try:
            return os.path.realpath(os.fspath(path))
        except (TypeError, ValueError):
            return str(path)

    def _persisted_owned(self, db):
        return {row[0] for row in db.execute('SELECT name FROM tenant_owned')}

    def _has_physical_data(self, db, name):
        return db.execute(
            'SELECT 1 FROM records WHERE key GLOB ? LIMIT 1',
            ('tenant/%s/*' % name,)).fetchone() is not None

    def _move_record(self, db, name):
        return db.execute(
            'SELECT dest, state, nkeys FROM tenant_moves WHERE name=?',
            (name,)).fetchone()

    def move_tenant(self, name, destination, *, on_boundary=None):
        """Hand ``name`` and its configuration to ``destination`` durably.

        Returns the number of configuration keys moved. The source keeps the
        bytes in ``records`` (so ``committed`` still observes them) but revokes
        its own write authorization and may no longer satisfy condition
        tickets with them. The destination installs the bytes and gains write
        authorization in a single SQLite transaction. Repeating the call for
        the same source/destination pair is an idempotent retry of the
        original move.
        """
        if not _validate_tenant_name(name):
            raise ValueError('name must be a valid tenant name')
        if on_boundary is not None and not callable(on_boundary):
            raise ValueError('on_boundary must be callable or None')
        if not isinstance(destination, Store):
            raise ValueError('destination must be another Store')
        if destination is self:
            raise ValueError('destination must be a different Store')
        if self._file_identity(self.path) == self._file_identity(
                destination.path):
            raise ValueError('destination must be a different SQLite file')
        with self._mutex, destination._mutex:
            dest_path = self._file_identity(destination.path)
            db = self._connect()
            try:
                source_enabled = self._tenancy_on(db)
                dest_enabled = destination._tenancy_on(db)
            finally:
                db.close()
            if not source_enabled:
                raise ValueError('source tenant authorization is not enabled')
            if not dest_enabled:
                raise ValueError('destination tenant authorization is not enabled')
            return self._move(name, destination, dest_path, on_boundary)

    def _move(self, name, destination, dest_path, on_boundary):
        sealed = self._seal_source(name, destination, dest_path)
        if sealed is None:
            return self._continue(name, destination, dest_path, on_boundary)
        data, nkeys = sealed
        destination._activate(name, data, self._file_identity(self.path),
                              nkeys, on_boundary)
        return nkeys

    def _seal_source(self, name, destination, dest_path):
        """First half: reject early, then seal the tenant in one transaction.

        Returns ``(data, nkeys)`` when this call sealed the tenant, or
        ``None`` when it was already sealed by an earlier attempt (which the
        caller continues).
        """
        db = self._connect_immediate()
        try:
            db.execute('BEGIN IMMEDIATE')
            try:
                record = self._move_record(db, name)
                if record is not None:
                    if record[0] != dest_path:
                        raise TenantMoveRejected(
                            'source-bound-to-another-destination')
                    # Already sealed by an earlier attempt: continue with it.
                    db.rollback()
                    return None
                if name not in self._persisted_owned(db):
                    raise TenantMoveRejected('source-does-not-own-tenant')
                # The destination check runs inside the source write lock so
                # no concurrent first attempt can race past this rejection.
                reject = destination._incoming_rejection(name)
                if reject is not None:
                    raise TenantMoveRejected(reject)
                data = dict(db.execute(
                    'SELECT key, data FROM records WHERE key GLOB ? ORDER BY key',
                    ('tenant/%s/*' % name,)))
                self._check_move_limits(data)
                db.executemany(
                    'INSERT OR REPLACE INTO tenant_archive (tenant, key, data) '
                    'VALUES (?,?,?)',
                    ((name, key, value) for key, value in data.items()))
                db.execute('DELETE FROM tenant_owned WHERE name=?', (name,))
                db.execute('INSERT INTO tenant_moves VALUES (?,?,?,?)',
                           (name, dest_path, 'sealed', len(data)))
                db.commit()
            except BaseException:
                db.rollback()
                raise
        finally:
            db.close()
        return data, len(data)

    @staticmethod
    def _check_move_limits(data):
        if len(data) > _MAX_MOVE_KEYS:
            raise TenantMoveRejected('tenant-too-many-keys')
        if any(len(key.encode('utf-8')) > _MAX_KEY_BYTES for key in data):
            raise TenantMoveRejected('tenant-key-too-large')
        if any(len(value) > _MAX_VALUE_BYTES for value in data.values()):
            raise TenantMoveRejected('tenant-value-too-large')
        if sum(len(value) for value in data.values()) > _MAX_MOVE_TOTAL_BYTES:
            raise TenantMoveRejected('tenant-total-bytes-too-large')

    def _archived(self, name):
        db = self._connect()
        try:
            rows = dict(db.execute(
                'SELECT key, data FROM tenant_archive WHERE tenant=?',
                (name,)))
        finally:
            db.close()
        return rows

    def _continue(self, name, destination, dest_path, on_boundary):
        """Second half: finish a tenant whose source is already sealed."""
        db = self._connect()
        try:
            record = self._move_record(db, name)
        finally:
            db.close()
        if record is None or record[0] != dest_path:
            raise TenantMoveRejected('source-bound-to-another-destination')
        if destination._handoff_completed(name, self._file_identity(self.path)):
            return record[2]
        data = self._archived(name)
        self._check_move_limits(data)
        destination._activate(name, data, self._file_identity(self.path),
                              record[2], on_boundary)
        return record[2]

    def _incoming_rejection(self, name):
        """Return a rejection reason for a first handoff, or ``None``.

        Physical tenant data is reported before an existing authorization,
        both read from the destination's persisted state.
        """
        db = self._connect()
        try:
            owns = name in self._persisted_owned(db)
            has_data = self._has_physical_data(db, name)
        finally:
            db.close()
        if has_data:
            return 'destination-has-physical-tenant-data'
        if owns:
            return 'destination-already-owns-tenant'
        return None

    def _handoff_completed(self, name, source_path):
        db = self._connect()
        try:
            row = db.execute(
                'SELECT dest, state FROM tenant_moves WHERE name=?',
                (name,)).fetchone()
        finally:
            db.close()
        return row is not None and row[0] == source_path and row[1] == 'sealed'

    def _activate(self, name, data, source_path, nkeys, on_boundary):
        """Install bytes and write authorization in one destination commit."""
        if self._handoff_completed(name, source_path):
            return
        db = self._connect_immediate()
        revision = None
        try:
            db.execute('BEGIN IMMEDIATE')
            try:
                # Re-check under the write lock: a concurrent retry for the
                # same pair may have already committed; then this is a no-op.
                row = db.execute(
                    'SELECT dest, state FROM tenant_moves WHERE name=?',
                    (name,)).fetchone()
                if row is not None and row[0] == source_path and row[1] == 'sealed':
                    db.rollback()
                    return
                owns = name in self._persisted_owned(db)
                has_data = self._has_physical_data(db, name)
                if has_data:
                    raise TenantMoveRejected(
                        'destination-has-physical-tenant-data')
                if owns:
                    raise TenantMoveRejected('destination-already-owns-tenant')
                db.executemany(_UPSERT, data.items())
                revision = self._record_revision(db, data)
                db.execute('INSERT INTO tenant_owned (name) VALUES (?)', (name,))
                db.execute('INSERT INTO tenant_moves VALUES (?,?,?,?)',
                           (name, source_path, 'sealed', nkeys))
                if on_boundary is not None:
                    on_boundary('before_activate')
                db.commit()
            except BaseException:
                db.rollback()
                raise
        finally:
            db.close()
        if revision is not None:
            self._revision = revision
        if on_boundary is not None:
            on_boundary('after_activate')


class DeploymentTarget:
    """Offline installation target backed by one independent SQLite file.

    All durable state -- the quota, the active channel selections and their
    asset bytes, and the single pending package with its staged bytes --
    lives in the file. A new coordinator instance (or a separate process) can
    resume after a restart using only the file plus supplied manifests and
    page bytes; the target never contacts the master ``Store``.
    """

    def __init__(self, path, *, capacity_bytes=None):
        self.path = path
        self._mutex = RLock()
        if capacity_bytes is not None and not (
                _is_int(capacity_bytes)
                and _TARGET_CAPACITY_MIN <= capacity_bytes
                <= _TARGET_CAPACITY_MAX):
            raise ValueError(
                'capacity_bytes must be a positive integer between 1 and '
                '32 MiB')
        with closing(self._connect()) as db, db:
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if 'tmeta' not in tables:
                if capacity_bytes is None:
                    raise ValueError(
                        'capacity_bytes is required when creating a new '
                        'deployment target (1 to 32 MiB)')
                db.executescript(
                    'CREATE TABLE tmeta (key TEXT PRIMARY KEY, '
                    'value TEXT NOT NULL);'
                    'CREATE TABLE t_assets (key TEXT PRIMARY KEY, '
                    'data BLOB NOT NULL);'
                    'CREATE TABLE active_channels (channel TEXT PRIMARY KEY, '
                    'root TEXT);'
                    'CREATE TABLE pending (id INTEGER PRIMARY KEY '
                    'CHECK (id = 1), revision INTEGER NOT NULL, '
                    'manifest_json TEXT NOT NULL, asset_count INTEGER NOT '
                    'NULL, channel_count INTEGER NOT NULL);')
                db.execute('INSERT INTO tmeta (key, value) VALUES (?,?)',
                           ('capacity', str(capacity_bytes)))
                self._capacity = capacity_bytes
            else:
                row = db.execute(
                    "SELECT value FROM tmeta WHERE key='capacity'").fetchone()
                if row is None:
                    if capacity_bytes is None:
                        raise ValueError(
                            'deployment target is missing its capacity record')
                    db.execute(
                        "INSERT INTO tmeta (key, value) VALUES ('capacity', ?)",
                        (str(capacity_bytes),))
                    self._capacity = capacity_bytes
                else:
                    stored = int(row[0])
                    if capacity_bytes is not None \
                            and capacity_bytes != stored:
                        raise ValueError(
                            'capacity_bytes cannot be changed on an existing '
                            'target (stored=%d, requested=%d)'
                            % (stored, capacity_bytes))
                    self._capacity = stored
                # Forward-compatible schema ensures the tables always exist.
                db.execute('CREATE TABLE IF NOT EXISTS t_assets ('
                           'key TEXT PRIMARY KEY, data BLOB NOT NULL)')
                db.execute('CREATE TABLE IF NOT EXISTS active_channels ('
                           'channel TEXT PRIMARY KEY, root TEXT)')
                db.execute('CREATE TABLE IF NOT EXISTS pending ('
                           'id INTEGER PRIMARY KEY CHECK (id = 1), '
                           'revision INTEGER NOT NULL, '
                           'manifest_json TEXT NOT NULL, '
                           'asset_count INTEGER NOT NULL, '
                           'channel_count INTEGER NOT NULL)')

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def _write_transaction(self):
        """Explicit immediate write transaction with the module's busy wait."""
        db = sqlite3.connect(self.path, timeout=2, isolation_level=None)

        @contextmanager
        def txn():
            try:
                db.execute('BEGIN IMMEDIATE')
                try:
                    yield db
                except BaseException:
                    db.rollback()
                    raise
                db.commit()
            finally:
                db.close()

        return txn()

    # ------------------------------------------------------------------
    # Manifest validation and canonical comparison
    # ------------------------------------------------------------------
    @staticmethod
    def _header_dependencies(value, key):
        newline = value.find(b'\n')
        if newline < 0:
            raise DeploymentRejected('invalid_asset', key)
        header = value[:newline]
        if not header:
            return ()
        try:
            return tuple(header.decode('ascii').split(','))
        except UnicodeDecodeError:
            raise DeploymentRejected('invalid_asset', key) from None

    def _validate_manifest(self, manifest):
        """Return ``(revision, channels, assets, canonical_json)``.

        Every structural problem is :class:`DeploymentRejected`
        ``'invalid_manifest'``; the canonical JSON makes a re-sent content
        identical manifest compare equal regardless of dict insertion order.
        """
        if not isinstance(manifest, dict):
            raise DeploymentRejected('invalid_manifest')
        revision = manifest.get('revision')
        if not _is_int(revision) or revision < 0:
            raise DeploymentRejected('invalid_manifest', 'revision')
        raw_channels = manifest.get('channels')
        if not isinstance(raw_channels, dict) \
                or not 1 <= len(raw_channels) <= _MAX_RELEASE_CHANNELS:
            raise DeploymentRejected('invalid_manifest', 'channels')
        channels = []
        for channel, root in raw_channels.items():
            if not isinstance(channel, str) \
                    or _CHANNEL_NAME_RE.fullmatch(channel) is None:
                raise DeploymentRejected(
                    'invalid_manifest',
                    channel if isinstance(channel, str) else None)
            if root is not None and (
                    not isinstance(root, str)
                    or Store._parse_asset_key(root) is None):
                raise DeploymentRejected(
                    'invalid_manifest', root if isinstance(root, str) else None)
            channels.append((channel, root))
        raw_assets = manifest.get('assets')
        if not isinstance(raw_assets, (list, tuple)) \
                or isinstance(raw_assets, (str, bytes)) \
                or len(raw_assets) > _MAX_RELEASE_ASSETS:
            raise DeploymentRejected('invalid_manifest', 'assets')
        assets = []
        keys = []
        for item in raw_assets:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise DeploymentRejected('invalid_manifest', 'assets')
            key, size = item
            if not isinstance(key, str) \
                    or Store._parse_asset_key(key) is None:
                raise DeploymentRejected(
                    'invalid_manifest', key if isinstance(key, str) else None)
            if not _is_int(size) \
                    or not _TARGET_ASSET_VALUE_MIN <= size <= _MAX_ASSET_VALUE:
                raise DeploymentRejected('invalid_manifest', key)
            assets.append((key, size))
            keys.append(key)
        if keys != sorted(keys) or len(set(keys)) != len(keys):
            raise DeploymentRejected('invalid_manifest', keys[0] if keys else None)
        listed = set(keys)
        for _channel, root in channels:
            if root is not None and root not in listed:
                raise DeploymentRejected('invalid_manifest', root)
        canonical = json.dumps(
            {'revision': revision,
             'channels': sorted(channels),
             'assets': [[key, size] for key, size in assets]},
            sort_keys=True, separators=(',', ':'))
        return revision, tuple(channels), tuple(assets), canonical

    @staticmethod
    def _load_pending(manifest_json):
        data = json.loads(manifest_json)
        channels = tuple((item[0], item[1]) for item in data['channels'])
        assets = tuple((item[0], item[1]) for item in data['assets'])
        return data['revision'], channels, assets

    @staticmethod
    def _walk_closure(db, roots):
        """All asset keys reachable from ``roots`` via saved header deps."""
        seen = set()
        stack = list(roots)
        while stack:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            row = db.execute('SELECT data FROM t_assets WHERE key=?',
                             (key,)).fetchone()
            if row is None:
                raise DeploymentRejected('missing_asset', key)
            for dep in DeploymentTarget._header_dependencies(row[0], key):
                if dep not in seen:
                    stack.append(dep)
        return seen

    # ------------------------------------------------------------------
    # Installation state machine
    # ------------------------------------------------------------------
    def begin_release(self, manifest):
        """Admit a manifest and return the sorted keys still to be staged."""
        with self._mutex:
            revision, channels, assets, canonical = \
                self._validate_manifest(manifest)
            with self._write_transaction() as db:
                pending = db.execute(
                    'SELECT manifest_json FROM pending WHERE id=1').fetchone()
                if pending is not None:
                    if pending[0] == canonical:
                        have = dict(db.execute(
                            'SELECT key, length(data) FROM t_assets'))
                        return tuple(key for key, size in assets
                                     if have.get(key) != size)
                    raise DeploymentRejected('busy')
                # Bill the union of the still-retained active closure and the
                # planned package set, each full key counted once at its
                # original value length.
                have = dict(db.execute(
                    'SELECT key, length(data) FROM t_assets'))
                billed = dict(have)
                for key, size in assets:
                    active_size = billed.get(key)
                    if active_size is not None and active_size != size:
                        raise DeploymentRejected('invalid_manifest', key)
                    billed[key] = size
                required = sum(billed.values())
                if required > self._capacity:
                    # No pending row is created: the target keeps serving the
                    # active configuration and the slot stays free.
                    raise DeploymentRejected('capacity', required=required)
                missing = tuple(key for key, size in assets
                                if have.get(key) != size)
                db.execute(
                    'INSERT INTO pending (id, revision, manifest_json, '
                    'asset_count, channel_count) VALUES (1, ?, ?, ?, ?)',
                    (revision, canonical, len(assets), len(channels)))
            return missing

    def stage_release(self, rows):
        """Validate and save one 1..32-row page of the pending package."""
        with self._mutex:
            if not isinstance(rows, (list, tuple)) \
                    or isinstance(rows, (str, bytes)):
                raise ValueError(
                    'rows must be a list or tuple of (key, bytes) pairs')
            if not 1 <= len(rows) <= _TARGET_STAGE_MAX_ROWS:
                raise ValueError('stage_release accepts 1 to 32 rows per batch')
            with closing(self._connect()) as db:
                pending = db.execute(
                    'SELECT manifest_json FROM pending WHERE id=1').fetchone()
            if pending is None:
                raise ValueError('no release is currently being prepared')
            _revision, _channels, assets = self._load_pending(pending[0])
            sizes = dict(assets)
            prepared = []
            total = 0
            for item in rows:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError('each row must be a (key, bytes) pair')
                key, value = item
                if not isinstance(key, str) or not isinstance(value, bytes):
                    raise ValueError('each row must pair a str key with bytes')
                if key not in sizes:
                    raise DeploymentRejected('invalid_asset', key)
                if len(value) != sizes[key]:
                    raise DeploymentRejected('invalid_asset', key)
                # Key digest, header grammar and strictly-lower rank rules.
                try:
                    Store._validate_asset_value(key, value)
                except AssetRejected as exc:
                    raise DeploymentRejected('invalid_asset', key) from exc
                total += len(value)
                prepared.append((key, value))
            if total > _TARGET_STAGE_MAX_BYTES:
                raise ValueError(
                    'each stage batch may total at most 256 KiB')
            with self._write_transaction() as db:
                # The whole validated batch lands in one transaction; repeated
                # or duplicate keys are idempotent and never double-counted.
                db.executemany(
                    'INSERT OR IGNORE INTO t_assets (key, data) '
                    'VALUES (?,?)', prepared)

    def activate_release(self):
        """Verify the complete closure and atomically replace the active set.

        Returns the source revision installed. Any rejection or real SQLite
        error leaves the previous active configuration and already-staged
        bytes usable; the pending package can be completed and retried.
        """
        with self._mutex:
            with self._write_transaction() as db:
                pending = db.execute(
                    'SELECT revision, manifest_json FROM pending '
                    'WHERE id=1').fetchone()
                if pending is None:
                    raise ValueError(
                        'no release is currently being prepared')
                revision, manifest_json = pending
                _rev, channels, assets = self._load_pending(manifest_json)
                manifest_keys = {key for key, _size in assets}
                # Verify from the bytes actually saved on this target.
                seen = set()
                stack = [root for _channel, root in channels if root is not None]
                while stack:
                    key = stack.pop()
                    if key in seen:
                        continue
                    seen.add(key)
                    row = db.execute(
                        'SELECT data FROM t_assets WHERE key=?',
                        (key,)).fetchone()
                    if row is None:
                        raise DeploymentRejected('missing_asset', key)
                    if key not in manifest_keys:
                        # An unlisted transitive dependency: even bytes still
                        # present from the old active config cannot satisfy it.
                        raise DeploymentRejected('invalid_manifest', key)
                    for dep in self._header_dependencies(row[0], key):
                        if dep not in seen:
                            stack.append(dep)
                extra = sorted(manifest_keys - seen)
                if extra:
                    # Listed but unreachable from the requested channels.
                    raise DeploymentRejected('invalid_manifest', extra[0])
                # Single atomic switch: selections, retained bytes and the
                # pending marker all commit together.
                db.execute('DELETE FROM active_channels')
                db.executemany(
                    'INSERT INTO active_channels (channel, root) '
                    'VALUES (?,?)', channels)
                if manifest_keys:
                    placeholders = ','.join('?' for _ in manifest_keys)
                    db.execute(
                        'DELETE FROM t_assets WHERE key NOT IN (%s)'
                        % placeholders, tuple(manifest_keys))
                else:
                    db.execute('DELETE FROM t_assets')
                db.execute(
                    "INSERT INTO tmeta (key, value) "
                    "VALUES ('active_revision', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(revision),))
                db.execute('DELETE FROM pending WHERE id=1')
            return revision

    def cancel_release(self):
        """Drop the pending package and its exclusive bytes; keep active."""
        with self._mutex:
            with self._write_transaction() as db:
                pending = db.execute(
                    'SELECT manifest_json FROM pending WHERE id=1').fetchone()
                if pending is None:
                    # Repeated cancellation is a no-op.
                    return
                _revision, channels, assets = \
                    self._load_pending(pending[0])
                candidate_keys = {key for key, _size in assets}
                active_roots = [
                    root for _channel, root in
                    db.execute('SELECT channel, root FROM active_channels')
                    if root is not None]
                active_closure = self._walk_closure(db, active_roots)
                exclusive = candidate_keys - active_closure
                db.execute('DELETE FROM pending WHERE id=1')
                if exclusive:
                    placeholders = ','.join('?' for _ in exclusive)
                    db.execute(
                        'DELETE FROM t_assets WHERE key IN (%s)'
                        % placeholders, tuple(exclusive))

    def read_release(self, channels):
        """Read the active package's ``(revision, selections, rows)``.

        Returns ``None`` before the first successful activation. Every byte,
        channel selection and the revision come from one consistent read of
        the activated package; the pending package is never mixed in.
        """
        names = Store._check_release_channels(channels)
        with self._mutex, closing(self._connect()) as db:
            revision_row = db.execute(
                "SELECT value FROM tmeta WHERE key='active_revision'").fetchone()
            if revision_row is None:
                return None
            revision = int(revision_row[0])
            selections = {}
            roots = []
            for name in names:
                row = db.execute(
                    'SELECT root FROM active_channels WHERE channel=?',
                    (name,)).fetchone()
                root = None if row is None or row[0] is None else row[0]
                selections[name] = root
                if root is not None:
                    roots.append(root)
            reached = self._walk_closure(db, roots)
            if reached:
                placeholders = ','.join('?' for _ in reached)
                rows = tuple(sorted(
                    (key, data) for key, data in db.execute(
                        'SELECT key, data FROM t_assets WHERE key IN (%s)'
                        % placeholders, tuple(reached))))
            else:
                rows = ()
        return revision, selections, rows


class Replica:
    """Read-only config copy rebuilt from one :class:`Store`."""

    def __init__(self, path):
        self.path = path
        self._mutex = RLock()
        self._closed = False
        self._mode = None          # None | 'inc' | 'snap'
        self._want_snapshot = False
        self._offset = 0
        self._snapshot = None
        with closing(self._connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS rmeta '
                       '(key TEXT PRIMARY KEY, value INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS replica_records '
                       '(key TEXT PRIMARY KEY, data BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS stage_rows '
                       '(key TEXT PRIMARY KEY, data BLOB NOT NULL)')
            db.execute("INSERT OR IGNORE INTO rmeta VALUES ('rev', NULL)")
            # An interrupted transfer is always restarted from the last
            # actually published revision.
            db.execute('DELETE FROM stage_rows')
            row = db.execute(
                "SELECT value FROM rmeta WHERE key='rev'").fetchone()
            self._published = row[0]

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    # ------------------------------------------------------------------
    # Synchronization state machine
    # ------------------------------------------------------------------
    def step(self, source, *, limit=32):
        if not _is_int(limit) or not 1 <= limit <= _MAX_BATCH_KEYS:
            raise ValueError('limit must be an integer between 1 and 32')
        with self._mutex:
            if self._closed:
                raise ValueError('replica is closed')
            try:
                if self._mode is None:
                    if self._published is None or self._want_snapshot:
                        return self._open_snapshot(source, limit)
                    return self._begin_incremental(source, limit)
                if self._mode == 'inc':
                    return self._continue_incremental(source, limit)
                return self._continue_snapshot(source, limit)
            except sqlite3.Error:
                # Published data is untouched (every local write rolled back).
                # Restart this transfer from its first page after recovery.
                self._abandon_transfer_locked()
                raise

    def _clear_stage(self, db):
        db.execute('DELETE FROM stage_rows')

    def _load_stage(self, db, rows):
        db.executemany('INSERT INTO stage_rows (key, data) VALUES (?,?)', rows)

    def _abandon_transfer_locked(self):
        if self._snapshot is not None:
            try:
                self._snapshot.close()
            except sqlite3.Error:
                pass
            self._snapshot = None
            self._want_snapshot = True
        self._mode = None
        self._offset = 0

    def _begin_incremental(self, source, limit):
        with closing(self._connect()) as db, db:
            self._clear_stage(db)
        try:
            page = source.read_change(self._published, offset=0, limit=limit)
        except ChangeGap as gap:
            self._want_snapshot = True
            return 'gap'
        if page is None:
            return 'idle'
        revision, rows, done = page
        with closing(self._connect()) as db, db:
            self._load_stage(db, rows)
        self._offset = len(rows)
        if done:
            self._publish_incremental(revision)
            return 'published'
        self._mode = 'inc'
        return 'partial'

    def _continue_incremental(self, source, limit):
        try:
            page = source.read_change(
                self._published, offset=self._offset, limit=limit)
        except ChangeGap:
            with closing(self._connect()) as db, db:
                self._clear_stage(db)
            self._mode = None
            self._offset = 0
            self._want_snapshot = True
            return 'gap'
        revision, rows, done = page
        with closing(self._connect()) as db, db:
            self._load_stage(db, rows)
        self._offset += len(rows)
        if done:
            self._publish_incremental(revision)
            return 'published'
        return 'partial'

    def _publish_incremental(self, revision):
        with closing(self._connect()) as db, db:
            # Every staged row is the committed value for its key, so a
            # replace keeps the page atomic without an UPSERT clause.
            db.execute(
                'INSERT OR REPLACE INTO replica_records (key, data) '
                'SELECT key, data FROM stage_rows')
            db.execute("UPDATE rmeta SET value=? WHERE key='rev'", (revision,))
            self._clear_stage(db)
        self._published = revision
        self._mode = None
        self._offset = 0
        self._want_snapshot = False

    def _open_snapshot(self, source, limit):
        snapshot = source.open_snapshot()
        self._snapshot = snapshot
        self._mode = 'snap'
        self._offset = 0
        with closing(self._connect()) as db, db:
            self._clear_stage(db)
        rows, done = snapshot.next_page(limit)
        with closing(self._connect()) as db, db:
            self._load_stage(db, rows)
        self._offset = len(rows)
        if done:
            self._publish_snapshot(snapshot.revision)
            return 'published'
        return 'partial'

    def _continue_snapshot(self, source, limit):
        rows, done = self._snapshot.next_page(limit)
        with closing(self._connect()) as db, db:
            self._load_stage(db, rows)
        self._offset += len(rows)
        if done:
            self._publish_snapshot(self._snapshot.revision)
            return 'published'
        return 'partial'

    def _publish_snapshot(self, revision):
        with closing(self._connect()) as db, db:
            db.execute('DELETE FROM replica_records')
            db.execute(
                'INSERT INTO replica_records (key, data) '
                'SELECT key, data FROM stage_rows')
            db.execute("UPDATE rmeta SET value=? WHERE key='rev'", (revision,))
            self._clear_stage(db)
        self._published = revision
        self._snapshot = None
        self._mode = None
        self._offset = 0
        self._want_snapshot = False

    # ------------------------------------------------------------------
    # Published reads
    # ------------------------------------------------------------------
    def read(self, keys):
        if not isinstance(keys, (list, tuple)) or isinstance(keys, str):
            raise ValueError('keys must be a list or tuple of 1 to 32 strings')
        if not 1 <= len(keys) <= _MAX_BATCH_KEYS:
            raise ValueError('keys must contain 1 to 32 entries')
        seen = set()
        for key in keys:
            if not isinstance(key, str) or not key:
                raise ValueError('every key must be a nonempty string')
            if key in seen:
                raise ValueError('keys must be unique')
            seen.add(key)
        with self._mutex:
            if self._closed:
                raise ValueError('replica is closed')
            with closing(self._connect()) as db:
                revision = db.execute(
                    "SELECT value FROM rmeta WHERE key='rev'").fetchone()[0]
                if revision is None:
                    return None
                placeholders = ','.join('?' for _ in keys)
                found = dict(db.execute(
                    'SELECT key, data FROM replica_records '
                    'WHERE key IN (%s)' % placeholders, tuple(keys)))
        values = {key: found.get(key) for key in keys}
        return revision, values

    def close(self):
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            if self._snapshot is not None:
                self._snapshot.close()
                self._snapshot = None
            self._mode = None
