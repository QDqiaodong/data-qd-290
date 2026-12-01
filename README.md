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

## Tenant authorization and moving one tenant to another file

Keys of the form `tenant/<name>/<suffix>` belong to one tenant, identified
only by the complete `<name>` (1–32 lowercase ASCII letters, digits or
hyphens, starting with a letter). So `tenant/blue-ops/a` and `tenant/blue/a`
are different tenants, while `tenant/blue-ops/a` and `tenant/blue-ops/b`
share `blue-ops`. Keys that do not match the format keep the original rules.

`Store(path, *, owned_tenants=None)` enables this file once for the listed
tenants (at most 64, unique, valid names; an empty list is allowed). If any
existing tenant-shaped key belongs to a name outside the list the constructor
raises `ValueError` and enables nothing. The list is persisted: reopening with
no argument keeps it, and passing a list again raises `ValueError`. A file
created without `owned_tenants` keeps the unrestricted rules.

When enabled, `commit` checks every staged tenant at commit time and
`advance_batch` checks every write and `expect` tenant when it actually
attempts the ticket. A foreign tenant raises the public `NamespaceDenied`
(attribute `tenant`; the Python-first name when several are foreign). One
foreign key rejects the whole transaction (nothing is written, and `abort`
still discards it), and a denied ticket terminates while releasing its
protection. `NamespaceDenied` takes precedence over a simultaneous
`BatchMismatch`. The checks read persisted state, so a handle opened earlier
or work staged before a handoff still obey the new ownership.

`origin.move_tenant(name, destination, *, on_boundary=None) -> int` hands one
tenant from `origin` to another open `Store` on a different SQLite file (plain
local files, default rollback journal). Both files must be enabled and the
source must own the tenant. It copies the tenant's configuration (up to 96
keys, 256 UTF-8 bytes per key, 64 KiB per value, 4 MiB total) in one SQLite
transaction on each side, so the copied data is a single existing `Store`
commit in the destination's change log (an empty tenant writes nothing). The
destination gains the data and write authorization together. The source keeps
the bytes in `records` (so `committed()` still sees them) but loses write
authorization, and archived bytes never satisfy a condition ticket.

`TenantMoveRejected` (nonempty `reason`) refuses a bad handoff without changing
either side: source does not own the tenant, destination already owns it,
destination already holds physical data for it (reported first when both are
true), the data exceeds the caps, or the source is already bound to another
destination. A malformed name, a destination that is not a different `Store`
over a different file, or a file whose tenant authorization is not enabled
raises `ValueError`. Real SQLite errors still propagate as `sqlite3`
exceptions, never granting write authorization with half the data.

### Resuming after a process dies

At most one file is ever authorized to write the tenant. A handoff first seals
the source (revokes its authorization and records the destination), then lets
the destination commit the archived bytes and gain authorization. The
`on_boundary` callback receives:

- `'before_activate'` — the data is ready, the destination has not committed
  yet. If the process ends here, the destination stays unauthorized.
- `'after_activate'` — the source is sealed and the destination has the data
  and authorization; the call has not returned.

Both files read their admission state from SQLite, so reopening always
reflects the last durable state. If the destination never committed, the
source is still sealed; if its authorization was never revoked either, both
files may refuse until the same pair is resumed. Either way, the persisted
record remembers which file the tenant is bound to, so a different empty
destination cannot take over; only the original pair may finish. A repeated
call with the same `name` and file pair returns the original key count, even
after the destination later changed or added keys, and never overwrites those
newer bytes or creates a second data commit.

```python
from transactions import Store

# Each file is normally coordinated by one instance; a dedicated process may
# reopen the pair to start or resume the handoff while old coordinators stay
# open. Both files were enabled earlier (or are enabled here).
a = Store('config-a.db', owned_tenants=['blue', 'green'])
b = Store('config-b.db', owned_tenants=['red', 'blue-ops'])

moved = a.move_tenant('blue', b)


def resume_after_crash(point):
    # In the process that performs (or resumes) the handoff, a fresh pair of
    # handles picks up the durable state; old coordinators may stay open.
    source = Store('config-a.db')
    destination = Store('config-b.db')
    if point == 'before_activate':
        # The destination did not commit: source admission is unchanged.
        # Resuming with the *same* pair is what completes it.
        return source.move_tenant('blue', destination)
    if point == 'after_activate':
        # Already complete: this is an idempotent retry.
        return source.move_tenant('blue', destination)


# The tenant is now writable only through b; a still serves green.
```

Python 3.9+ and the standard library.

## Trial-run (fork) branches and promotion

A branch pins a small, fixed set of keys at one committed revision so a test
process can inspect a proposed configuration without disturbing production.
Branches live in their own tables in the same SQLite file, so they survive a
reopen and do not touch `records`, the change log, snapshots or a `Replica`.

- `fork_branch(name, keys) -> int` creates a branch and returns the pinned
  revision. `name` is 1–32 lowercase letters, digits or hyphens starting with a
  letter. `keys` is 1–256 unique keys (same rules as batch keys); missing keys
  pin as absent and an empty byte value is a real value. A selected existing
  value over 64 KiB raises `ValueError`. At most four branches are live at once;
  a bad or duplicate name/count raises `ValueError` and changes nothing.
- `edit_branch(name, writes)` atomically updates 1–32 proposals. `bytes` is the
  proposed value and `None` clears that proposal (restoring the pinned view); a
  branch never proposes deleting a production key. Each value is ≤ 64 KiB, a
  branch holds ≤ 32 proposals and ≤ 256 KiB total; exceeding a limit or naming
  an unselected key raises `ValueError` and applies no part of the edit.
- `read_branch(name, keys) -> (revision, values)` reads 1–32 selected keys from
  the trial view, reusing `Replica.read`'s missing-key convention. A proposal
  shadows the pinned baseline; later production writes, trimming and tenant
  handoffs never move the baseline.
- `drop_branch(name)` discards the branch. `KeyError` for an unknown valid name,
  `ValueError` for any other bad argument.

Creation, editing, reading and dropping never change production records,
revision numbers or replica-visible content.

`promote_branch(name) -> int | None` compares each proposal's pinned baseline,
proposed value and the current production value in one SQLite write
transaction. A proposal equal to its baseline means "no intended change", so a
newer production value is kept; production already equal to the proposal is not
rewritten; only keys whose production value still equals the baseline are
written. A key where all three differ raises `BranchRejected('conflict', key)`
for the Python-first conflicting key and promotes nothing. After the actual
write set is fixed, the same tenant authorization, unfinished-key/conditional
ticket protection and enabled catalog channel checks run as on a normal commit
(`NamespaceDenied`, `BranchRejected('write_busy', key)` and `AssetRejected`
respectively); the call registers no ticket and releases no lock. On success the
branch closes and a single ordinary production revision is produced for the
records that actually change; with nothing to write the branch closes and
`None` is returned with no revision. A real SQLite error rolls everything back
and leaves the branch, its baseline and its proposals intact so the same
`promote_branch` can be retried against the then-latest production values.

```python
from transactions import BranchRejected, Store

store = Store('config.db')
base = store.fork_branch('trial', ['service.body', 'service.version'])
store.edit_branch('trial', {'service.body': b'new-body'})

try:
    store.promote_branch('trial')
except BranchRejected as error:
    if error.reason == 'conflict':
        # Drop just the conflicting proposal; every other proposal stays.
        store.edit_branch('trial', {error.key: None})
        store.promote_branch('trial')
    # 'write_busy' instead names a key held by an old transaction or an
    # unfinished ticket: let that work finish, then promote again.

# A SQLite failure keeps the branch; repair the database and retry the same
# branch (latest production values are rechecked on each promotion):
#   try: store.promote_branch('trial')
#   except sqlite3.Error: ...  # repair, then call promote_branch('trial') again
```

Python 3.9+ and the standard library.

## Immutable asset catalog and online reclamation

`Store(path, *, managed_assets=False)` adds a second, immutable key space in
the same SQLite file. The catalog lives in its own `assets` table: asset keys
never appear in `records`, the change log, snapshots or tenant checks, and a
plain `records` key with the same spelling is fully independent. The flag is
persisted once and cannot be turned off; enabling it on a file whose
`records` already hold any `live/` key raises `ValueError` and changes
nothing. A store opened without the flag keeps the original rules, including
ordinary `live/` bytes, and the asset methods raise `ValueError`.

`put_assets(assets)` accepts 1–32 `asset/<rank>/<digest>` keys (rank `0`–`7`,
digest the lowercase SHA-256 of the whole value). Each value is an ASCII
dependency header (0–4 distinct, strictly lower-ranked complete asset keys,
comma-joined), a newline, then arbitrary bytes. Values are at most 64 KiB,
each batch at most 256 KiB and the catalog at most 4096 assets. Referencers
may land before their dependencies, identical re-uploads are no-ops, and a
reclaimed key can be uploaded again. The whole batch is one SQLite
transaction. Structural problems raise `AssetRejected('invalid_record',
key)` and exceeded limits raise `AssetRejected('capacity')`.

Channel pointers stay ordinary `records` rows named `live/<channel>` (1–32
lowercase letters, digits or hyphens, starting with a letter) whose value is
one complete asset key or `b''`; at most 64 channels exist and one legacy
transaction or ticket may switch at most 32 of them. At commit (legacy
transaction) or at the actual `advance_batch` attempt (ticket, after the
tenant and `expect` checks), every switched non-empty channel must reach its
target and all transitive dependencies within 128 distinct assets, in the
same SQLite transaction as the pointer write. A missing dependency raises
`AssetRejected('missing_asset', key)` naming a real missing key; nothing is
written and a rejected ticket terminates and releases its key protection.

`read_channel_assets(channel, *, expected)` rechecks that the channel still
equals the value a `Replica.read` returned and, in one consistent read,
delivers every currently reachable asset as a key-sorted tuple of
`(key, bytes)`. Empty and unset channels return `()`; a stale selection
raises `AssetRejected('channel_changed', 'live/<channel>')` so the caller
can reread the channel and retry.

`begin_asset_sweep()` starts a round and `sweep_assets(limit=...)` advances
it in independent SQLite transactions (one Store, one round at a time,
`limit` 1–32, no locks held between steps). Active channels and every asset
first landing during the round are protection roots; anything reachable
from them through the current catalog is kept, and assets that stay
unprotected for the whole round are physically deleted. Uploads, channel
switches and ordinary commits interleave freely between steps. A real
SQLite error rolls the failed step back without partial deletes, and the
same Store retries it after repair.

```python
import hashlib
from transactions import AssetRejected, Replica, Store


def make_asset(rank, deps=(), body=b'body'):
    value = ','.join(deps).encode('ascii') + b'\n' + body
    return 'asset/%d/%s' % (rank, hashlib.sha256(value).hexdigest()), value


store = Store('config.db', managed_assets=True)
leaf, leaf_bytes = make_asset(0, body=b'leaf')
mid, mid_bytes = make_asset(1, [leaf], b'middle')
root, root_bytes = make_asset(2, [mid], b'root')

# 1. Upload the referencer first; the deep dependency is still missing.
store.put_assets({root: root_bytes, mid: mid_bytes})
ticket = store.submit_batch({'live/blue': root.encode()})
try:
    store.advance_batch()
except AssetRejected as error:
    assert error.reason == 'missing_asset'
    # Backfill the actual missing dependency, then re-register the ticket.
    store.put_assets({leaf: leaf_bytes})
    ticket = store.submit_batch({'live/blue': root.encode()})
    store.advance_batch()

# 2. A deployer reads the pointer from a replica, then fetches bytes from
#    the master; a stale selection is reported instead of mis-delivered.
replica = Replica('config-replica.db')
while replica.step(store) != 'idle':
    pass
_revision, values = replica.read(['live/blue'])
try:
    bundle = store.read_channel_assets('blue', expected=values['live/blue'])
except AssetRejected as error:
    if error.reason == 'channel_changed':
        _revision, values = replica.read(['live/blue'])  # reread and retry
        bundle = store.read_channel_assets(
            'blue', expected=values['live/blue'])

# 3. Reclaim everything no active channel (and no upload during the round)
#    can still reach, in small online steps alongside normal traffic.
store.begin_asset_sweep()
while True:
    done, removed = store.sweep_assets(limit=8)
    if done:
        break  # removed is the sorted tuple of physically deleted keys
```

## Running the tests

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
.venv/bin/python -B demo_replica.py
.venv/bin/python -B demo_tenant_handoff.py
.venv/bin/python -B demo_branch.py
```

```text
waiting=WriteResult(staged=False, victim=None) cycle=WriteResult(staged=False, victim=2) refused=2 committed=(('A', b'old-a'), ('B', b'old-b'))
```

`demo_tenant_handoff.py` kills a real child process at each boundary and then
reopens both files, showing that the destination refuses `blue` before
activation, that both sides keep writing their own `green`/`red`, and that
after activation the destination owns the copied `blue` bytes while the source
keeps writing `green`.
