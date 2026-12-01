"""Coordinate key writes with strict two-phase locking and deadlock recovery.

The same module also publishes a paginated change log of every successful
non-empty commit and a read-only :class:`Replica` that follows a single
:class:`Store` through a separate SQLite file.
"""
import sqlite3
from contextlib import closing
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


class DeadlockVictim(Exception):
    pass


class BatchFull(Exception):
    pass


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
    def __init__(self, path, *, retained_commits=None):
        self.path = path
        self._mutex = RLock()
        self._next_id = 1
        self._open = {}
        self._owners = {}
        self._victims = set()
        self._next_ticket = 1
        self._batches = {}
        self._snapshot_active = False
        if retained_commits is not None and (
                not _is_int(retained_commits)
                or not _MIN_RETAINED_COMMITS <= retained_commits
                <= _MAX_RETAINED_COMMITS):
            raise ValueError('retained_commits must be an integer between 2 and 128')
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

    def _connect(self):
        return sqlite3.connect(self.path, timeout=2)

    def _record_revision(self, db, writes):
        """Insert the change log inside the caller's open transaction."""
        if not writes:
            return None
        revision = self._revision + 1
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
            try:
                with closing(self._connect()) as db, db:
                    self._verify_expect(db, batch)
                    db.executemany(_UPSERT, batch.writes.items())
                    revision = self._record_revision(db, batch.writes)
            except BatchMismatch:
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
            with closing(self._connect()) as db, db:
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
