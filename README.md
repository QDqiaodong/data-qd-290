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

## Change log, retention, and snapshots

Every successful non-empty legacy commit or conditional batch appends one
monotonic revision: revision 0 is the `records` content present when an old
database is first opened, and later revisions start at 1. Empty commits,
aborts, deadlock victims, `BatchMismatch`, and failed SQLite transactions make
no revision. The new rows are written in the same SQLite transaction as
`records`, so a trigger failure rolls back the change log too.

`Store(path, *, retained_commits=None)` controls how many recent revisions keep
their change bodies (default 32, allowed range 2–128). The setting is stored in
the database: omitting the argument keeps it, passing a different value raises
`ValueError`. Trimmed revisions are still numbered, but reading one raises
`ChangeGap` (attributes `after`, `oldest`).

`read_change(after, *, offset=0, limit=32)` pages revision `after + 1`; keep
`after` fixed and advance `offset` by the number of rows already read. It
returns `(revision, rows, done)`, `None` when `after` is the current revision,
and `ChangeGap` when the requested revision was trimmed. `open_snapshot()`
returns a pager pinned to one revision: even if the master commits and trims
that revision away before the last page, every page still delivers the pinned
data. Only one snapshot may be open at a time (`SnapshotBusy`); finishing or
closing it releases the slot.

## Read-only replica with online rebuild

`Replica(path)` is a separate SQLite file that follows one `Store`. Each
`step(source, *, limit=32)` requests at most one page and returns one of:

- `'idle'` — the published revision already equals the master revision.
- `'partial'` — a transfer is in progress; readers keep the old revision.
- `'published'` — a complete commit or snapshot was atomically installed.
- `'gap'` — the master already trimmed the next incremental revision; the
  unfinished transfer was discarded and the next step rebuilds from a snapshot.

`read(keys)` returns `None` before the first publish, otherwise
`(revision, values)` where every value comes from that same revision (missing
keys map to `None`). Reopening the replica file resumes from the last published
revision; an interrupted first publish simply restarts. Cross-page state lives
in SQLite staging tables, so the Python working set stays one page large.

```python
import sqlite3

from transactions import ChangeGap, Replica, Store

store = Store('config.db', retained_commits=8)
replica = Replica('config-replica.db')


def catch_up():
    """Keep driving until the replica is idle, surviving gaps and faults."""
    while True:
        try:
            outcome = replica.step(store)
        except sqlite3.Error:
            # A master read or replica write failed inside SQLite. The
            # published revision is untouched and the in-flight transfer is
            # restarted from its first page on the next call. Repair the
            # database (e.g. free disk space, remove a test trigger) and
            # call step again with the same arguments.
            continue
        if outcome == 'gap':
            # The needed revision aged out of the retention window. The
            # replica already discarded the partial increment; just keep
            # stepping: the next calls open a snapshot rebuild and publish
            # the current master revision atomically.
            continue
        if outcome == 'idle':
            return
        # 'partial' and 'published' both mean: call step again to continue.


catch_up()
view = replica.read(['service.body', 'service.version'])
if view is None:
    ...  # no publish yet (only possible before the first successful sync)
else:
    revision, values = view  # all values share this one revision
```

A `ChangeGap` raised directly from `Store.read_change` carries `after` (the
last revision the caller had) and `oldest` (the first revision still readable);
the replica turns the same condition into the `'gap'` step outcome without
exposing partially transferred data. Any `sqlite3.Error` from either database
leaves the last published revision intact, so retrying `step` after the fault
is repaired always completes the synchronization.

Python 3.9+ and the standard library.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
.venv/bin/python -B demo_replica.py
```

```text
waiting=WriteResult(staged=False, victim=None) cycle=WriteResult(staged=False, victim=2) refused=2 committed=(('A', b'old-a'), ('B', b'old-b'))
```
