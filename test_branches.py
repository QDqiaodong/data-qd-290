"""Acceptance scenarios for trial-run (fork) branches and promotion."""
import sqlite3
import tracemalloc
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import (
    AssetRejected,
    BranchRejected,
    NamespaceDenied,
    Replica,
    Store,
)


def raw_connect(path):
    return sqlite3.connect(path)


def rows(path):
    with closing(raw_connect(path)) as db:
        return tuple(db.execute('SELECT key, data FROM records ORDER BY key'))


def drive(replica, store):
    while True:
        outcome = replica.step(store)
        if outcome == 'idle':
            return


class ForkReadTests(unittest.TestCase):
    def test_branch_pins_baseline_across_production_trim_and_handoff(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            other = Path(temp) / 'other.db'
            store = Store(master, retained_commits=2, owned_tenants=['green'])
            big = b'B' * (60 * 1024)
            tx = store.begin()
            store.write(tx, 'cfg/large', big)
            store.write(tx, 'cfg/plain', b'old-plain')
            store.write(tx, 'tenant/green/k', b'green')
            store.commit(tx)

            # The donor file owns `blue` and will hand it in after forking.
            donor = Store(other, owned_tenants=['blue'])
            tx = donor.begin()
            donor.write(tx, 'tenant/blue/port', b'5555')
            donor.commit(tx)

            snapshot = store.open_snapshot()
            branch_rev = store.fork_branch(
                'trial', ['cfg/large', 'cfg/plain', 'tenant/blue/port'])
            self.assertEqual(branch_rev, store._revision)

            # Production moves on: update the large value, rotate the change
            # log far enough to trim the branch's base revision, and hand in
            # the blue tenant.
            tx = store.begin()
            store.write(tx, 'cfg/large', b'new-large')
            store.commit(tx)
            for index in range(4):
                tx = store.begin()
                store.write(tx, 'noise/%d' % index, b'n')
                store.commit(tx)
            donor.move_tenant('blue', store)

            # Reopen: the branch only belongs to this file and still reads the
            # old large value, the old plain config, and the pinned-missing
            # port. Production already shows the new value and port.
            reopened = Store(master)
            revision, values = reopened.read_branch(
                'trial', ['cfg/large', 'cfg/plain', 'tenant/blue/port'])
            self.assertEqual(revision, branch_rev)
            self.assertEqual(values['cfg/large'], big)
            self.assertEqual(values['cfg/plain'], b'old-plain')
            self.assertIsNone(values['tenant/blue/port'])
            production = dict(reopened.committed())
            self.assertEqual(production['cfg/large'], b'new-large')
            self.assertEqual(production['tenant/blue/port'], b'5555')
            # The ordinary snapshot coexisted with fork/read without blocking.
            snapshot.close()

            # A missing key and an empty value are different states.
            tx = reopened.begin()
            reopened.write(tx, 'cfg/empty', b'')
            reopened.commit(tx)
            reopened.fork_branch('empty-check', ['cfg/empty', 'cfg/absent'])
            _rev, vals = reopened.read_branch('empty-check',
                                              ['cfg/empty', 'cfg/absent'])
            self.assertEqual(vals, {'cfg/empty': b'', 'cfg/absent': None})
            reopened.drop_branch('trial')
            reopened.drop_branch('empty-check')

    def test_large_fork_reads_old_values_under_memory_limit_after_trim(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            donor_path = Path(temp) / 'donor.db'
            store = Store(master, retained_commits=2, owned_tenants=['green'])
            keys = ['big-128/%03d' % i for i in range(128)]
            values = {
                key: ('%03d' % i).encode() + b'Z' * (64 * 1024 - 3)
                for i, key in enumerate(keys)
            }
            for start in range(0, 128, 32):
                tx = store.begin()
                for key in keys[start:start + 32]:
                    store.write(tx, key, values[key])
                store.write(tx, 'cfg/plain', b'old-plain')
                store.commit(tx)
            self.assertEqual(len(set(values.values())), 128)
            # A normal snapshot is open when the branch is created.
            snapshot = store.open_snapshot()

            # Donor hands `blue` in later; its port key does not exist here.
            donor = Store(donor_path, owned_tenants=['blue'])
            tx = donor.begin()
            donor.write(tx, 'tenant/blue/port', b'5555')
            donor.commit(tx)

            tracemalloc.start()
            try:
                branch_rev = store.fork_branch(
                    'huge', keys + ['cfg/plain', 'tenant/blue/port'])
                # Production updates one selected big value ...
                update = {keys[5]: b'Z' * (64 * 1024)}
                tx = store.begin()
                for key, value in update.items():
                    store.write(tx, key, value)
                store.commit(tx)
                # ... and enough traffic arrives to trim the branch's base.
                for index in range(2):
                    tx = store.begin()
                    store.write(tx, 'noise/%d' % index, b'n')
                    store.commit(tx)
                donor.move_tenant('blue', store)
                snapshot.close()
                store = Store(master)            # reopen the file
                page = keys[:4]                  # at most 4 values
                revision, got = store.read_branch('huge', page)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertLess(peak, 3 * 1024 * 1024, peak)
            self.assertEqual(revision, branch_rev)
            for key in page:
                self.assertEqual(len(values[key]), 64 * 1024)
                self.assertEqual(got[key], values[key])
            # The unedited config and the originally missing port are pinned.
            _rev, extra = store.read_branch('huge', ['cfg/plain', 'tenant/blue/port'])
            self.assertEqual(extra, {'cfg/plain': b'old-plain',
                                     'tenant/blue/port': None})
            # Production meanwhile shows the new big value and handed-in port.
            production = dict(store.committed())
            self.assertEqual(production[keys[5]], b'Z' * (64 * 1024))
            self.assertEqual(production['tenant/blue/port'], b'5555')
            # The branch base revision was really trimmed from the log.
            with closing(raw_connect(master)) as db:
                oldest = db.execute('SELECT MIN(revision) FROM changes').fetchone()[0]
            self.assertGreater(oldest, branch_rev)
            store.drop_branch('huge')


class BranchBehaviourTests(unittest.TestCase):
    def test_create_edit_read_drop_do_not_touch_production(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            store = Store(master)
            tx = store.begin()
            store.write(tx, 'A', b'a0')
            store.write(tx, 'B', b'b0')
            store.commit(tx)
            before = rows(master)
            revision = store._revision

            self.assertEqual(store.fork_branch('t', ['A', 'B', 'C']), revision)
            store.edit_branch('t', {'A': b'a-new', 'C': b'c-new'})
            self.assertEqual(
                store.read_branch('t', ['A', 'B', 'C']),
                (revision, {'A': b'a-new', 'B': b'b0', 'C': b'c-new'}))
            # None clears a proposal and restores the baseline view.
            store.edit_branch('t', {'A': None})
            self.assertEqual(store.read_branch('t', ['A'])[1]['A'], b'a0')
            store.drop_branch('t')
            self.assertEqual(rows(master), before)
            self.assertEqual(store._revision, revision)
            with self.assertRaises(KeyError):
                store.read_branch('t', ['A'])

    def test_validation_and_limits(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            tx = store.begin()
            store.write(tx, 'A', b'a')
            store.commit(tx)
            # Bad branch names.
            for bad in ('', 'Upper', 'a_b', 'a' * 33, 7, '1abc', 'a!'):
                with self.assertRaises(ValueError):
                    store.fork_branch(bad, ['A'])
            # Bad key sets.
            with self.assertRaises(ValueError):
                store.fork_branch('x', [])
            with self.assertRaises(ValueError):
                store.fork_branch('x', ['A', 'A'])
            with self.assertRaises(ValueError):
                store.fork_branch('x', ['K%03d' % i for i in range(257)])
            with self.assertRaises(ValueError):
                store.fork_branch('x', ['K' * 257])
            with self.assertRaises(ValueError):
                store.fork_branch('x', 'A')
            # Existing values larger than 64 KiB are refused.
            tx = store.begin()
            store.write(tx, 'huge', b'x')
            store.commit(tx)
            with closing(raw_connect(Path(temp) / 'master.db')) as db, db:
                db.execute('UPDATE records SET data=? WHERE key=?',
                           (b'x' * (64 * 1024 + 1), 'huge'))
            with self.assertRaises(ValueError):
                store.fork_branch('big', ['huge'])

            # Four live branches, the fifth is refused and no branch suffers.
            for name in ('b1', 'b2', 'b3', 'b4'):
                store.fork_branch(name, ['A'])
            with self.assertRaises(ValueError):
                store.fork_branch('b5', ['A'])
            with self.assertRaises(ValueError):
                store.fork_branch('b1', ['A'])       # duplicate name
            self.assertEqual(store.read_branch('b1', ['A'])[0], store._revision)
            store.drop_branch('b1')
            store.fork_branch('b1', ['A'])           # name reusable after drop

            # edit: keys must be selected, atomic on failure, size caps.
            store.edit_branch('b2', {'A': b'a2'})
            with self.assertRaises(ValueError):
                store.edit_branch('b2', {'A': b'ok', 'nope': b'x'})
            self.assertEqual(store.read_branch('b2', ['A'])[1]['A'], b'a2')
            with self.assertRaises(ValueError):
                store.edit_branch('b2', {'A': 'not bytes'})
            with self.assertRaises(ValueError):
                store.edit_branch('b2', {})
            with self.assertRaises(ValueError):
                store.edit_branch('b2', {'K%d' % i: b'x' for i in range(33)})
            with self.assertRaises(ValueError):
                store.edit_branch('b2', {'A': b'x' * (64 * 1024 + 1)})
            with self.assertRaises(KeyError):
                store.edit_branch('missing', {'A': b'x'})
            # read: only selected keys, 1-32 of them.
            with self.assertRaises(KeyError):
                store.read_branch('missing', ['A'])
            with self.assertRaises(ValueError):
                store.read_branch('b2', [])
            with self.assertRaises(ValueError):
                store.read_branch('b2', ['K%d' % i for i in range(33)])
            with self.assertRaises(ValueError):
                store.read_branch('b2', ['A', 'not-selected'])
            # drop argument rules.
            with self.assertRaises(KeyError):
                store.drop_branch('missing')
            with self.assertRaises(ValueError):
                store.drop_branch('Bad_Name')


class PromoteTests(unittest.TestCase):
    def _seed(self, store, values):
        tx = store.begin()
        for key, value in values.items():
            store.write(tx, key, value)
        store.commit(tx)

    def test_four_way_outcomes_and_sorted_conflict(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'master.db'
            store = Store(path)
            self._seed(store, {
                'unchanged_baseline': b'base',
                'already_reached': b'base',
                'needs_write': b'base',
                'conflicting': b'base',
            })
            store.fork_branch('t', ['unchanged_baseline', 'already_reached',
                                    'needs_write', 'conflicting'])
            store.edit_branch('t', {
                'unchanged_baseline': b'base',   # equals baseline, intent none
                'already_reached': b'prod',      # production will reach it
                'needs_write': b'new',           # production stays at baseline
                'conflicting': b'new',           # production takes a third value
            })
            # Production evolves after the fork.
            self._seed(store, {
                'unchanged_baseline': b'prod-moved',
                'already_reached': b'prod',
                'conflicting': b'third',
            })
            before = rows(path)
            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'conflict')
            self.assertEqual(caught.exception.key, 'conflicting')
            self.assertEqual(rows(path), before)
            # Branch stays readable and editable after a conflict.
            self.assertEqual(store.read_branch('t', ['needs_write'])[1],
                             {'needs_write': b'new'})
            # Clearing the conflicting proposal lets the rest promote; the
            # production-moved baseline key is preserved, already-reached key
            # is not rewritten, and needs_write lands.
            store.edit_branch('t', {'conflicting': None})
            revision_before = store._revision
            new_revision = store.promote_branch('t')
            self.assertEqual(new_revision, revision_before + 1)
            committed = dict(store.committed())
            self.assertEqual(committed['unchanged_baseline'], b'prod-moved')
            self.assertEqual(committed['already_reached'], b'prod')
            self.assertEqual(committed['needs_write'], b'new')
            self.assertEqual(committed['conflicting'], b'third')
            # Only the record that still needed a write is in the change.
            with closing(raw_connect(path)) as db:
                changes = tuple(db.execute(
                    'SELECT key, data FROM changes WHERE revision=?',
                    (new_revision,)))
            self.assertEqual(changes, (('needs_write', b'new'),))
            # Branch is closed and its name reusable.
            with self.assertRaises(KeyError):
                store.read_branch('t', ['needs_write'])
            store.fork_branch('t', ['needs_write'])
            store.drop_branch('t')

    def test_write_busy_from_old_holder_and_condition_ticket(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            self._seed(store, {'A': b'base', 'B': b'base'})
            store.fork_branch('t', ['A', 'B'])
            store.edit_branch('t', {'A': b'a-new', 'B': b'b-new'})

            # Old legacy transaction holds B.
            holder = store.begin()
            store.write(holder, 'B', b'held')
            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'write_busy')
            self.assertEqual(caught.exception.key, 'B')
            self.assertEqual(dict(store.committed()), {'A': b'base', 'B': b'base'})
            store.abort(holder)

            # An unfinished condition ticket merely protects A; B is idle.
            ticket = store.submit_batch({'Z': b'z'}, expect={'A': b'base'})
            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'write_busy')
            self.assertEqual(caught.exception.key, 'A')
            self.assertEqual(dict(store.committed()), {'A': b'base', 'B': b'base'})
            # The ticket and its order are untouched; it still runs normally.
            store.cancel_batch(ticket)
            self.assertEqual(store.promote_branch('t'), store._revision)
            self.assertEqual(dict(store.committed())['A'], b'a-new')
            self.assertEqual(dict(store.committed())['B'], b'b-new')

    def test_sorted_conflict_then_handoff_port_conflict(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            donor_path = Path(temp) / 'donor.db'
            store = Store(master, owned_tenants=['green'])
            self._seed(store, {'alpha': b'base', 'beta': b'base'})
            # The port key does not exist yet in production.
            donor = Store(donor_path, owned_tenants=['blue'])
            tx = donor.begin()
            donor.write(tx, 'tenant/blue/port', b'5555')
            donor.commit(tx)

            store.fork_branch('t', ['alpha', 'beta', 'tenant/blue/port'])
            store.edit_branch('t', {'alpha': b'trial', 'beta': b'trial',
                                    'tenant/blue/port': b'9999'})
            # Production changes both plain keys, then `blue` is handed in
            # with a port already different from the proposal.
            self._seed(store, {'alpha': b'third', 'beta': b'third'})
            donor.move_tenant('blue', store)
            before = rows(master)

            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'conflict')
            self.assertEqual(caught.exception.key, 'alpha')   # Python-first
            self.assertEqual(rows(master), before)
            store.edit_branch('t', {'alpha': None})
            # `beta` is still a conflict too (equal priority with the port);
            # but a three-way divergence among plain keys wins first.
            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'conflict')
            self.assertEqual(caught.exception.key, 'beta')
            self.assertEqual(rows(master), before)
            store.edit_branch('t', {'beta': None})
            # Now only the port conflict remains: production got 5555 via the
            # handoff while the proposal is 9999 (baseline was absent).
            with self.assertRaises(BranchRejected) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.reason, 'conflict')
            self.assertEqual(caught.exception.key, 'tenant/blue/port')
            self.assertEqual(rows(master), before)

    def test_latest_production_values_are_rechecked_on_retry(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            self._seed(store, {'A': b'base'})
            store.fork_branch('t', ['A'])
            store.edit_branch('t', {'A': b'trial'})
            # Production independently reaches the proposed value.
            self._seed(store, {'A': b'trial'})
            revision = store._revision
            self.assertIsNone(store.promote_branch('t'))
            self.assertEqual(store._revision, revision)
            with self.assertRaises(KeyError):
                store.read_branch('t', ['A'])

    def test_no_effective_change_closes_branch_without_revision(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            self._seed(store, {'A': b'base'})
            store.fork_branch('t', ['A', 'later-empty'])
            store.edit_branch('t', {'A': b'base', 'later-empty': b''})
            # Production independently installs exactly the proposed bytes.
            self._seed(store, {'later-empty': b''})
            revision = store._revision
            self.assertIsNone(store.promote_branch('t'))
            self.assertEqual(store._revision, revision)
            with self.assertRaises(KeyError):
                store.read_branch('t', ['A'])

    def test_sqlite_fault_keeps_branch_and_retries_with_latest_values(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'master.db'
            store = Store(path)
            self._seed(store, {'keep': b'base-keep', 'flip': b'base-flip',
                               'add': b'base-add'})
            store.fork_branch('t', ['keep', 'flip', 'add', 'missing'])
            store.edit_branch('t', {
                'keep': b'base-keep',       # equals baseline: intent none
                'flip': b'trial-flip',      # must actually write
                'add': b'prod-add',         # production will reach it
                'missing': b'',             # missing -> empty byte
            })
            # Production moves on: `keep` changes (preserve it), `add` reaches
            # the proposal (skip it). Only `flip` and `missing` need writes.
            self._seed(store, {'keep': b'prod-keep', 'add': b'prod-add'})

            replica = Replica(Path(temp) / 'replica.db')
            drive(replica, store)
            published_before = replica.read(['keep'])[0]

            with closing(raw_connect(path)) as db, db:
                db.execute(
                    "CREATE TRIGGER fail_flip BEFORE INSERT ON records "
                    "WHEN NEW.key='flip' BEGIN SELECT RAISE(ABORT,'fault'); END")
                db.execute(
                    "CREATE TRIGGER fail_flip_up BEFORE UPDATE ON records "
                    "WHEN NEW.key='flip' BEGIN SELECT RAISE(ABORT,'fault'); END")
            revision = store._revision
            before = rows(path)
            with self.assertRaises(sqlite3.IntegrityError):
                store.promote_branch('t')
            self.assertEqual(rows(path), before)
            self.assertEqual(store._revision, revision)
            # Draft survives intact.
            self.assertEqual(
                store.read_branch('t', ['keep', 'flip'])[1],
                {'keep': b'base-keep', 'flip': b'trial-flip'})

            # Repair; promote again with the same branch.
            with closing(raw_connect(path)) as db, db:
                db.execute('DROP TRIGGER fail_flip')
                db.execute('DROP TRIGGER fail_flip_up')
            new_revision = store.promote_branch('t')
            self.assertEqual(new_revision, revision + 1)
            self.assertEqual(dict(store.committed()), {
                'keep': b'prod-keep', 'flip': b'trial-flip',
                'add': b'prod-add', 'missing': b''})
            with closing(raw_connect(path)) as db:
                changes = tuple(db.execute(
                    'SELECT key, data FROM changes WHERE revision=? ORDER BY key',
                    (new_revision,)))
            self.assertEqual(changes, (
                ('flip', b'trial-flip'), ('missing', b'')))

            # The replica pulls this single new revision in two pages. The
            # first page keeps the old production revision visible; the
            # second publishes the whole promoted result.
            self.assertEqual(replica.step(store, limit=1), 'partial')
            self.assertEqual(replica.read(['keep', 'flip', 'add', 'missing'])[0],
                             published_before)
            self.assertEqual(replica.step(store, limit=1), 'published')
            self.assertEqual(
                replica.read(['keep', 'flip', 'add', 'missing']),
                (new_revision, {
                    'keep': b'prod-keep', 'flip': b'trial-flip',
                    'add': b'prod-add', 'missing': b''}))
            self.assertEqual(replica.step(store, limit=1), 'idle')

    def test_promotion_keeps_unrelated_production_changes(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            self._seed(store, {'shared': b'base', 'mine': b'base'})
            store.fork_branch('t', ['shared', 'mine'])
            store.edit_branch('t', {'shared': b'trial'})
            # Production modifies an unrelated key and the untouched baseline.
            self._seed(store, {'mine': b'prod-change', 'other': b'o'})
            new_revision = store.promote_branch('t')
            committed = dict(store.committed())
            self.assertEqual(committed['shared'], b'trial')
            self.assertEqual(committed['mine'], b'prod-change')
            self.assertEqual(committed['other'], b'o')
            self.assertIsNotNone(new_revision)
            with closing(raw_connect(Path(temp) / 'master.db')) as db:
                changes = tuple(db.execute(
                    'SELECT key, data FROM changes WHERE revision=?',
                    (new_revision,)))
            self.assertEqual(changes, (('shared', b'trial'),))


class NamespaceTests(unittest.TestCase):
    def test_handed_off_tenant_draft_is_denied_and_rejected_whole(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            donor_path = Path(temp) / 'donor.db'
            store = Store(master, owned_tenants=['blue', 'green'])
            tx = store.begin()
            store.write(tx, 'tenant/blue/port', b'7000')
            store.write(tx, 'tenant/green/g', b'g0')
            store.write(tx, 'cfg/other', b'o0')
            store.commit(tx)

            store.fork_branch('t', ['tenant/blue/port', 'cfg/other'])
            store.edit_branch('t', {'tenant/blue/port': b'7001',
                                    'cfg/other': b'o1'})

            # Hand `blue` to a different file after the draft exists.
            donor = Store(donor_path, owned_tenants=['red'])
            store.move_tenant('blue', donor)
            before = rows(master)
            with self.assertRaises(NamespaceDenied) as caught:
                store.promote_branch('t')
            self.assertEqual(caught.exception.tenant, 'blue')
            # The other actual write in the same batch did not land either.
            self.assertEqual(rows(master), before)
            self.assertEqual(dict(store.committed())['cfg/other'], b'o0')
            # The branch and its archive-backed baseline survive the denial.
            self.assertEqual(
                store.read_branch('t', ['tenant/blue/port'])[1],
                {'tenant/blue/port': b'7001'})
            # Clearing the tenant proposal lets the local write promote.
            store.edit_branch('t', {'tenant/blue/port': None})
            self.assertIsNotNone(store.promote_branch('t'))
            self.assertEqual(dict(store.committed())['cfg/other'], b'o1')
            # The archived blue bytes are still observed on the source.
            self.assertEqual(dict(store.committed())['tenant/blue/port'], b'7000')

    def test_kept_production_keys_skip_write_checks(self):
        with TemporaryDirectory() as temp:
            master = Path(temp) / 'master.db'
            donor_path = Path(temp) / 'donor.db'
            store = Store(master, owned_tenants=['blue', 'green'])
            tx = store.begin()
            store.write(tx, 'tenant/blue/port', b'7000')
            store.write(tx, 'cfg/a', b'a0')
            store.commit(tx)
            store.fork_branch('t', ['tenant/blue/port', 'cfg/a'])
            # The blue proposal equals its baseline (no intended change).
            store.edit_branch('t', {'tenant/blue/port': b'7000',
                                    'cfg/a': b'a1'})
            donor = Store(donor_path, owned_tenants=['red'])
            store.move_tenant('blue', donor)
            # The retained blue key is not part of the actual write set, so
            # the handoff does not deny the local promotion of cfg/a.
            new_revision = store.promote_branch('t')
            self.assertIsNotNone(new_revision)
            committed = dict(store.committed())
            self.assertEqual(committed['cfg/a'], b'a1')
            self.assertEqual(committed['tenant/blue/port'], b'7000')

    def test_asset_channel_preview_and_missing_asset_on_promote(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db', managed_assets=True)
            leaf_key = 'asset/0/' + 'a' * 64
            # A channel proposal that points at a not-yet-uploaded asset.
            store.fork_branch('deploy', ['live/blue'])
            store.edit_branch('deploy', {'live/blue': leaf_key.encode()})
            # Preview the missing-asset channel proposal from the branch.
            revision, values = store.read_branch('deploy', ['live/blue'])
            self.assertEqual(values['live/blue'], leaf_key.encode())
            with self.assertRaises(AssetRejected) as caught:
                store.promote_branch('deploy')
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertIsNone(dict(store.committed()).get('live/blue'))
            # Upload the real asset, then the same branch switches the channel.
            import hashlib
            value = b'\nbody'
            leaf_key = 'asset/0/' + hashlib.sha256(value).hexdigest()
            store.edit_branch('deploy', {'live/blue': leaf_key.encode()})
            store.put_assets({leaf_key: value})
            new_revision = store.promote_branch('deploy')
            self.assertIsNotNone(new_revision)
            self.assertEqual(dict(store.committed())['live/blue'],
                             leaf_key.encode())


if __name__ == '__main__':
    unittest.main(verbosity=2)
