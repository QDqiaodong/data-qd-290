# Key-write transactions with deadlock recovery

`Store.begin` opens an application transaction. `write` takes an exclusive key lock and stages bytes. When a key is held elsewhere it returns a waiting result, and the caller retries the pending key. If a request closes a waits-for cycle, the store aborts the newest member, discards its staged bytes, and reports its ID. The victim sees `DeadlockVictim` on later writes or commit until acknowledged with `abort`.

`commit` applies every staged key in one SQLite transaction and releases locks only after commit succeeds. A failed SQLite commit leaves the application transaction available for retry or explicit abort. `committed` reports only durable database rows. Use one coordinating `Store` per file, with trusted participants writing through it. Locks and staged operations are process-local, and pending waiters retry rather than receiving an automatic grant. Fixtures use synthetic keys and a temporary database.

## Conditional batches for a config publisher

`submit_batch(writes, *, expect=None)` registers one atomic write set (1–32
keys, byte values up to 64 KiB each, 256 KiB total) and returns a process-local
ticket without touching SQLite. Every write key and condition key is protected
while the ticket is unfinished: legacy `write` calls for an idle protected key
wait, except for the old transactions already blocking that ticket along the
key-lock chains. Two batches only constrain each other when they share a key
and at least one of them writes it; sharing a read-only condition is free.

`advance_batch` attempts at most one eligible batch per call, lowest ticket
first. It rechecks every `expect` value inside the same SQLite transaction that
performs the writes, so a publisher can never install a body generated from an
old configuration. A mismatch raises `BatchMismatch` (with `ticket`, `key`,
`expected`, `actual`) and terminates that ticket without changing any row. A
SQLite error instead keeps the ticket, its place in the ordering, and its key
protection; fix the database and call `resume_batch(ticket)` to make it
eligible again. `cancel_batch(ticket)` drops an unfinished ticket and releases
its protection. Legacy `begin`/`write`/`commit` callers keep working unchanged
against the same `records` table.

```python
import sqlite3
import time

from transactions import BatchMismatch, Store

store = Store('config.db')
BODY_KEY, VERSION_KEY = 'service.body', 'service.version'


def _drive(ticket):
    """Advance until ticket commits, mismatches, or the caller must wait."""
    while True:
        try:
            advanced = store.advance_batch()
        except sqlite3.Error:
            # No rows were written: the ticket keeps its place and its key
            # protection. Repair the local database, then resume the same
            # ticket; its expect conditions are rechecked on the next try.
            store.resume_batch(ticket)
            continue
        if advanced == ticket:
            return 'committed'
        if advanced is None:
            return 'blocked'      # older tickets or legacy locks are in the way
        # Some other eligible ticket was advanced; keep driving the store.


def publish(body):
    current = dict(store.committed()).get(VERSION_KEY)  # bytes or None
    ticket = store.submit_batch(
        {BODY_KEY: body, VERSION_KEY: body + b':version'},
        expect={VERSION_KEY: current},
    )
    while True:
        try:
            outcome = _drive(ticket)
        except BatchMismatch as error:
            # Another writer changed a condition first. This ticket is gone;
            # reread the committed rows and register a batch from new state.
            committed = dict(store.committed())
            ticket = store.submit_batch(
                {BODY_KEY: body, VERSION_KEY: body + b':version2'},
                expect={VERSION_KEY: committed.get(error.key)},
            )
            continue
        if outcome == 'committed':
            return ticket
        time.sleep(0.01)          # wait for blockers, then drive it again
```

A mismatch never partially writes: on `BatchMismatch` the ticket is removed,
all its key protection is released, and every later conflicting ticket remains
free to proceed. `cancel_batch(ticket)` is the explicit way to abandon a ticket
(including a paused one) without writing `records`.

Python 3.9+ and the standard library.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

```text
waiting=WriteResult(staged=False, victim=None) cycle=WriteResult(staged=False, victim=2) refused=2 committed=(('A', b'old-a'), ('B', b'old-b'))
```
