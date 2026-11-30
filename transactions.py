"""Coordinate key writes with strict two-phase locking and deadlock recovery."""
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from threading import RLock

_MAX_BATCH_KEYS = 32
_MAX_LIVE_BATCHES = 128
_MAX_KEY_BYTES = 256
_MAX_VALUE_BYTES = 64 * 1024
_MAX_BATCH_TOTAL_BYTES = 256 * 1024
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


class Store:
    def __init__(self, path):
        self.path = path
        self._mutex = RLock()
        self._next_id = 1
        self._open = {}
        self._owners = {}
        self._victims = set()
        self._next_ticket = 1
        self._batches = {}
        with closing(self._connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, data BLOB NOT NULL)')

    def _connect(self):
        return sqlite3.connect(self.path, timeout=2)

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
            except BatchMismatch:
                self._batches.pop(batch.ticket, None)
                raise
            except sqlite3.Error:
                # The ticket keeps its place and its key protection; no rows
                # were written because the SQLite transaction rolled back.
                batch.paused = True
                raise
            self._batches.pop(batch.ticket, None)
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
            self._release(identity)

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
