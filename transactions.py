"""Coordinate key writes with strict two-phase locking and deadlock recovery."""
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from threading import RLock


class DeadlockVictim(Exception):
    pass


@dataclass
class Transaction:
    writes: dict = field(default_factory=dict)
    waiting: str = None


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
            self._owners[key] = identity
            tx.writes[key] = value
            return WriteResult(True, victim)

    def commit(self, identity):
        with self._mutex:
            tx = self._get(identity)
            if tx.waiting is not None:
                raise ValueError('transaction still has a pending key')
            with closing(self._connect()) as db, db:
                db.executemany('INSERT INTO records VALUES (?,?) ON CONFLICT(key) '
                               'DO UPDATE SET data=excluded.data', tx.writes.items())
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
            return tuple(db.execute('SELECT key,data FROM records ORDER BY key'))
