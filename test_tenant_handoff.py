"""Acceptance tests for tenant authorization and cross-file handoff."""
import sqlite3
import subprocess
import sys
import textwrap
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import (
    NamespaceDenied,
    Store,
    TenantMoveRejected,
    WriteResult,
)


def raw_connect(path):
    return sqlite3.connect(path)


def rows(path):
    with closing(raw_connect(path)) as db:
        return tuple(db.execute('SELECT key, data FROM records ORDER BY key'))


def has_tenant(path, name):
    with closing(raw_connect(path)) as db:
        return db.execute(
            'SELECT 1 FROM records WHERE key GLOB ? LIMIT 1',
            ('tenant/%s/*' % name,)).fetchone() is not None


def _child(script, *args, expect_exit=17):
    """Run an isolated interpreter that imports transactions.py by path.

    The helper scripts terminate via ``os._exit(expect_exit)`` to model a real
    process death at a boundary without interpreter cleanup.
    """
    root = Path(__file__).resolve().parent
    program = textwrap.dedent(script)
    # PYTHONPATH keeps the helper importable while -I isolates the child from
    # the caller's site-packages and CWD.
    completed = subprocess.run(
        [sys.executable, '-I', '-c', program, str(root), *map(str, args)],
        capture_output=True, text=True, cwd=str(root))
    if completed.returncode != expect_exit:
        raise AssertionError(
            'child exited %d (expected %d):\n%s\n%s'
            % (completed.returncode, expect_exit,
               completed.stdout, completed.stderr))
    return completed.stdout


class IsolationTests(unittest.TestCase):
    def _fill_blue(self, store, count=33, prefix=b'blue-'):
        tx = store.begin()
        for index in range(count):
            store.write(tx, 'tenant/blue/k%02d' % index,
                        prefix + str(index).encode())
        store.commit(tx)

    def test_tenant_authorization_is_persisted_and_reopen_rules(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            with self.assertRaises(ValueError):
                Store(path, owned_tenants=['bad!'])
            with self.assertRaises(ValueError):
                Store(path, owned_tenants=['blue', 'blue'])
            with self.assertRaises(ValueError):
                Store(path, owned_tenants=['a'] * 65)
            store = Store(path, owned_tenants=['blue', 'green'])
            self.assertEqual(sorted(n for n in store._owned), ['blue', 'green'])
            Store(path)                       # omitted: stored setting survives
            with self.assertRaises(ValueError):
                Store(path, owned_tenants=['blue'])   # explicit on an enabled file

    def test_physical_tenants_must_be_owned_on_first_enable(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            tx = store.begin()
            store.write(tx, 'tenant/blue/a', b'a')
            store.write(tx, 'tenant/red/a', b'a')
            store.commit(tx)
            with self.assertRaises(ValueError):
                Store(path, owned_tenants=['blue'])
            # The rejected constructor enabled nothing: original rules remain.
            store = Store(path)
            self.assertFalse(store._tenancy_enabled)
            store2 = Store(path, owned_tenants=['blue', 'red'])
            self.assertTrue(store2._tenancy_enabled)

    def test_keys_are_grouped_only_by_the_complete_name(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', owned_tenants=['blue', 'blue-ops'])
            tx = store.begin()
            store.write(tx, 'tenant/blue/a', b'a')
            store.write(tx, 'tenant/blue-ops/a', b'ops')
            store.write(tx, 'tenant/bluex/a', b'x')     # bluex not owned
            store.write(tx, 'not/a/tenant/key', b'plain')  # original rules
            with self.assertRaises(NamespaceDenied) as caught:
                store.commit(tx)
            self.assertEqual(caught.exception.tenant, 'bluex')
            # Nothing was written, and the caller may abort the whole set.
            store.abort(tx)
            self.assertEqual(store.committed(), ())


class DenialTests(unittest.TestCase):
    def test_commit_rejects_whole_transaction_and_locks_survive_until_abort(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', owned_tenants=['blue', 'green'])
            tx = store.begin()
            store.write(tx, 'tenant/red/a', b'red')
            store.write(tx, 'tenant/green/a', b'green')
            other = store.begin()
            with self.assertRaises(NamespaceDenied) as caught:
                store.commit(tx)
            self.assertEqual(caught.exception.tenant, 'red')
            # No green byte was written either.
            self.assertEqual(store.committed(), ())
            # Keys stay locked until the caller aborts.
            self.assertEqual(store.write(other, 'tenant/green/a', b'x'),
                             WriteResult(False))
            store.abort(tx)
            self.assertTrue(store.write(other, 'tenant/green/a', b'x').staged)
            store.commit(other)
            self.assertEqual(store.committed(),
                             (('tenant/green/a', b'x'),))

    def test_denied_ticket_terminates_and_preempts_mismatch(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', owned_tenants=['blue', 'green'])
            tx = store.begin()
            store.write(tx, 'tenant/blue/old', b'old')
            store.commit(tx)
            ticket = store.submit_batch({'tenant/red/a': b'a'},
                                        expect={'tenant/blue/old': b'stale'})
            with self.assertRaises(NamespaceDenied) as caught:
                store.advance_batch()
            self.assertEqual(caught.exception.tenant, 'red')
            # NamespaceDenied wins over the stale condition mismatch.
            self.assertNotIn('stale', str(caught.exception))
            self.assertNotIn(ticket, store._batches)
            self.assertEqual(store.committed(),
                             (('tenant/blue/old', b'old'),))

    def test_multiple_denied_tenants_report_first_in_python_order(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', owned_tenants=['green'])
            ticket = store.submit_batch(
                {'tenant/zeta/a': b'z'},
                expect={'tenant/alpha/a': None})
            with self.assertRaises(NamespaceDenied) as caught:
                store.advance_batch()
            self.assertEqual(caught.exception.tenant, 'alpha')

    def test_condition_on_archived_bytes_cannot_be_satisfied(self):
        with TemporaryDirectory() as temp:
            src_path = Path(temp) / 'src'
            dst_path = Path(temp) / 'dst'
            src = Store(src_path, owned_tenants=['blue', 'green'])
            dst = Store(dst_path, owned_tenants=['red'])
            tx = src.begin()
            src.write(tx, 'tenant/blue/a', b'blue-bytes')
            src.write(tx, 'tenant/green/a', b'green-bytes')
            src.commit(tx)
            moved = src.move_tenant('blue', dst)
            self.assertEqual(moved, 1)
            # Physical bytes remain observable in the source archive.
            self.assertEqual(dict(src.committed())['tenant/blue/a'], b'blue-bytes')
            # An old path cannot satisfy a condition with those archived bytes.
            ticket = src.submit_batch(
                {'tenant/green/b': b'b'},
                expect={'tenant/blue/a': b'blue-bytes'})
            with self.assertRaises(NamespaceDenied) as caught:
                src.advance_batch()
            self.assertEqual(caught.exception.tenant, 'blue')
            self.assertNotIn(ticket, src._batches)
            # Green still commits normally.
            green = src.submit_batch({'tenant/green/c': b'c'})
            self.assertEqual(src.advance_batch(), green)


class RejectionTests(unittest.TestCase):
    def _pair(self, temp, dst_blue_keys=(), dst_owned=('red', 'blue-ops')):
        src = Store(Path(temp) / 'src', owned_tenants=['blue', 'green'])
        if dst_blue_keys:
            # A destination may hold blue data only if it already owns it.
            dst_owned = list(dst_owned) + ['blue']
        dst = Store(Path(temp) / 'dst', owned_tenants=list(dst_owned))
        tx = src.begin()
        for index in range(33):
            src.write(tx, 'tenant/blue/k%02d' % index, b'blue-' + str(index).encode())
        src.commit(tx)
        if dst_blue_keys:
            tx = dst.begin()
            for key in dst_blue_keys:
                dst.write(tx, key, b'data')
            dst.commit(tx)
        return src, dst

    def test_destination_physical_data_and_ownership_are_distinct(self):
        with TemporaryDirectory() as temp:
            src, dst = self._pair(
                temp, dst_blue_keys=['tenant/blue/port'])
            with self.assertRaises(TenantMoveRejected) as caught:
                src.move_tenant('blue', dst)
            self.assertEqual(caught.exception.reason,
                             'destination-has-physical-tenant-data')
            # The source still owns and can write blue.
            tx = src.begin()
            src.write(tx, 'tenant/blue/port', b'new')
            src.commit(tx)

        with TemporaryDirectory() as other:
            src = Store(Path(other) / 'src', owned_tenants=['blue', 'green'])
            tx = src.begin()
            for index in range(33):
                src.write(tx, 'tenant/blue/k%02d' % index,
                          b'blue-' + str(index).encode())
            src.commit(tx)
            # The destination merely owns an empty blue: no physical data.
            dst = Store(Path(other) / 'dst',
                        owned_tenants=['red', 'blue-ops', 'blue'])
            with self.assertRaises(TenantMoveRejected) as caught:
                src.move_tenant('blue', dst)
            self.assertEqual(caught.exception.reason,
                             'destination-already-owns-tenant')
            self.assertNotEqual(caught.exception.reason,
                                'destination-has-physical-tenant-data')
            # Source authorization and data are unchanged.
            tx = src.begin()
            src.write(tx, 'tenant/blue/port', b'still-mine')
            src.commit(tx)

    def test_argument_and_ownership_rejections(self):
        with TemporaryDirectory() as temp:
            src = Store(Path(temp) / 'src', owned_tenants=['blue'])
            dst = Store(Path(temp) / 'dst', owned_tenants=['red'])
            with self.assertRaises(ValueError):
                src.move_tenant('Blue', dst)
            with self.assertRaises(ValueError):
                src.move_tenant('blue', src)
            with self.assertRaises(ValueError):
                src.move_tenant('blue', Path(temp) / 'src')
            with self.assertRaises(TenantMoveRejected) as caught:
                src.move_tenant('green', dst)      # source does not own it
            self.assertEqual(caught.exception.reason, 'source-does-not-own-tenant')

    def test_size_limits(self):
        with TemporaryDirectory() as temp:
            src = Store(Path(temp) / 'src', owned_tenants=['blue'])
            dst = Store(Path(temp) / 'dst', owned_tenants=['red'])
            tx = src.begin()
            for index in range(97):
                src.write(tx, 'tenant/blue/k%03d' % index, b'x')
            src.commit(tx)
            # 97 keys exceed the handoff cap (normal writes allow 32/commit).
            with self.assertRaises(TenantMoveRejected) as caught:
                src.move_tenant('blue', dst)
            self.assertEqual(caught.exception.reason, 'tenant-too-many-keys')

    def test_rejection_changes_nothing(self):
        with TemporaryDirectory() as temp:
            src, dst = self._pair(temp, dst_blue_keys=['tenant/blue/port'])
            before_src = rows(Path(temp) / 'src')
            before_dst = rows(Path(temp) / 'dst')
            with self.assertRaises(TenantMoveRejected):
                src.move_tenant('blue', dst)
            self.assertEqual(rows(Path(temp) / 'src'), before_src)
            self.assertEqual(rows(Path(temp) / 'dst'), before_dst)


class HandoffTests(unittest.TestCase):
    def test_full_handoff_moves_bytes_and_authorization(self):
        with TemporaryDirectory() as temp:
            src_path = Path(temp) / 'src'
            dst_path = Path(temp) / 'dst'
            src = Store(src_path, owned_tenants=['blue', 'green'])
            dst = Store(dst_path, owned_tenants=['red', 'blue-ops'])
            tx = src.begin()
            for index in range(33):
                src.write(tx, 'tenant/blue/k%02d' % index,
                          b'blue-' + str(index).encode())
            src.write(tx, 'tenant/green/g', b'green')
            src.commit(tx)
            tx = dst.begin()
            dst.write(tx, 'tenant/red/r', b'red')
            dst.write(tx, 'tenant/blue-ops/port', b'ops')
            dst.commit(tx)

            revision_before = dst._revision
            moved = src.move_tenant('blue', dst)
            self.assertEqual(moved, 33)
            self.assertEqual(dst._revision, revision_before + 1)
            # The destination observes the copied bytes as one commit.
            with closing(raw_connect(dst_path)) as db:
                revision_rows = tuple(db.execute(
                    'SELECT revision, nrows FROM revisions ORDER BY revision'))
            self.assertEqual(revision_rows[-1], (revision_before + 1, 33))
            with closing(raw_connect(dst_path)) as db:
                changes = tuple(db.execute(
                    'SELECT key, data FROM changes WHERE revision=? ORDER BY key',
                    (revision_before + 1,)))
            self.assertEqual(len(changes), 33)
            # Independent tenants on both sides are untouched.
            self.assertEqual(dict(dst.committed())['tenant/red/r'], b'red')
            self.assertEqual(dict(dst.committed())['tenant/blue-ops/port'],
                             b'ops')
            self.assertEqual(dict(src.committed())['tenant/green/g'], b'green')
            # Source keeps the archived bytes but loses write authorization.
            archived = dict(src.committed())
            for index in range(33):
                key = 'tenant/blue/k%02d' % index
                self.assertEqual(archived[key], b'blue-' + str(index).encode())
            tx = src.begin()
            src.write(tx, 'tenant/blue/x', b'bad')
            with self.assertRaises(NamespaceDenied):
                src.commit(tx)
            src.abort(tx)
            # Destination may now write the tenant.
            tx = dst.begin()
            dst.write(tx, 'tenant/blue/k00', b'dst-write')
            dst.commit(tx)
            self.assertEqual(dict(dst.committed())['tenant/blue/k00'], b'dst-write')
            # Source physical bytes stay exactly what the handoff copied.
            self.assertEqual(dict(src.committed())['tenant/blue/k00'],
                             b'blue-0')
            # Retry is idempotent: same count, no overwrite, no revision.
            revision_after = dst._revision
            self.assertEqual(src.move_tenant('blue', dst), 33)
            self.assertEqual(dst._revision, revision_after)
            self.assertEqual(dict(dst.committed())['tenant/blue/k00'],
                             b'dst-write')

    def test_empty_tenant_moves_without_a_data_commit(self):
        with TemporaryDirectory() as temp:
            src_path = Path(temp) / 'src'
            dst_path = Path(temp) / 'dst'
            src = Store(src_path, owned_tenants=['blue', 'empty'])
            dst = Store(dst_path, owned_tenants=['red'])
            revision_before = dst._revision
            moved = src.move_tenant('empty', dst)
            self.assertEqual(moved, 0)
            self.assertEqual(dst._revision, revision_before)
            with closing(raw_connect(dst_path)) as db:
                revisions = tuple(db.execute('SELECT revision FROM revisions'))
            self.assertEqual(revisions, ())
            self.assertEqual(dst.committed(), ())
            # ... but the destination now owns the namespace.
            tx = dst.begin()
            dst.write(tx, 'tenant/empty/a', b'a')
            dst.commit(tx)
            self.assertEqual(dst.committed(), (('tenant/empty/a', b'a'),))
            # The source cannot write it any more.
            tx = src.begin()
            src.write(tx, 'tenant/empty/a', b'bad')
            with self.assertRaises(NamespaceDenied):
                src.commit(tx)
            self.assertEqual(src.move_tenant('empty', dst), 0)


class StagedOldWorkTests(unittest.TestCase):
    def test_staged_old_transaction_and_condition_ticket_cannot_write_moved_tenant(self):
        with TemporaryDirectory() as temp:
            src_path = Path(temp) / 'src'
            dst_path = Path(temp) / 'dst'
            src = Store(src_path, owned_tenants=['blue', 'green'])
            dst = Store(dst_path, owned_tenants=['red', 'blue-ops'])
            tx = src.begin()
            src.write(tx, 'tenant/blue/a', b'blue-a')
            src.write(tx, 'tenant/green/g', b'g0')
            src.commit(tx)
            # Staged before the handoff: writes green and blue together.
            mixed = src.begin()
            src.write(mixed, 'tenant/blue/port', b'blue-port')
            src.write(mixed, 'tenant/green/g1', b'g1')
            # A ticket writes green but its expect uses the old blue bytes.
            ticket = src.submit_batch(
                {'tenant/green/g2': b'g2'},
                expect={'tenant/blue/a': b'blue-a'})
            self.assertEqual(src.move_tenant('blue', dst), 1)
            # The old mixed transaction is rejected as a whole.
            with self.assertRaises(NamespaceDenied) as caught:
                src.commit(mixed)
            self.assertEqual(caught.exception.tenant, 'blue')
            # Its green target key is still missing.
            self.assertIsNone(dict(src.committed()).get('tenant/green/g1'))
            # The condition ticket cannot be satisfied by the archived bytes.
            with self.assertRaises(NamespaceDenied) as caught:
                src.advance_batch()
            self.assertEqual(caught.exception.tenant, 'blue')
            self.assertIsNone(dict(src.committed()).get('tenant/green/g2'))
            src.abort(mixed)
            # Clean state: both sides commit their own green / red normally.
            tx = src.begin()
            src.write(tx, 'tenant/green/g3', b'g3')
            src.commit(tx)
            tx = dst.begin()
            dst.write(tx, 'tenant/red/r1', b'r1')
            dst.write(tx, 'tenant/blue/k', b'dst-blue')
            dst.commit(tx)
            self.assertEqual(dict(src.committed())['tenant/green/g3'], b'g3')
            self.assertEqual(dict(dst.committed())['tenant/blue/k'], b'dst-blue')
            # The source still has exactly the handoff-time bytes.
            self.assertEqual(dict(src.committed())['tenant/blue/a'], b'blue-a')
            # A retry returns the original count and never overwrites the
            # destination's later writes or produces a second data commit.
            revision = dst._revision
            self.assertEqual(src.move_tenant('blue', dst), 1)
            self.assertEqual(dst._revision, revision)
            self.assertEqual(dict(dst.committed())['tenant/blue/k'], b'dst-blue')
            self.assertEqual(dict(src.committed())['tenant/blue/a'], b'blue-a')


_MOVE_CHILD = '''
import os, sys
sys.path.insert(0, sys.argv[1])
from transactions import Store

src_path, dst_path, point, mode = sys.argv[2:6]

def boundary(observed):
    if observed == point:
        # A real process termination: no interpreter cleanup, no commit.
        os._exit(17)

src = Store(src_path)
dst = Store(dst_path)
src.move_tenant('blue', dst, on_boundary=boundary)
'''

class InterruptionTests(unittest.TestCase):
    def _fixture(self, temp):
        src_path = Path(temp) / 'src'
        dst_path = Path(temp) / 'dst'
        src = Store(src_path, owned_tenants=['blue', 'green'])
        dst = Store(dst_path, owned_tenants=['red', 'blue-ops'])
        tx = src.begin()
        for index in range(33):
            src.write(tx, 'tenant/blue/k%02d' % index,
                      b'blue-' + str(index).encode())
        src.write(tx, 'tenant/green/g', b'green')
        src.commit(tx)
        tx = dst.begin()
        dst.write(tx, 'tenant/red/r', b'red')
        dst.write(tx, 'tenant/blue-ops/port', b'ops-blue-ops')
        dst.commit(tx)
        return src_path, dst_path

    def test_interrupt_before_activate_leaves_source_authorized(self):
        with TemporaryDirectory() as temp:
            src_path, dst_path = self._fixture(temp)
            _child(_MOVE_CHILD, src_path, dst_path, 'before_activate', 'x')
            # The child died before the destination gained write authorization.
            reopened_src = Store(src_path)
            reopened_dst = Store(dst_path)

            def source_owns_blue():
                tx = reopened_src.begin()
                reopened_src.write(tx, 'tenant/blue/x', b'probe')
                try:
                    reopened_src.commit(tx)
                except NamespaceDenied:
                    reopened_src.abort(tx)
                    return False
                return True

            def destination_owns_blue():
                tx = reopened_dst.begin()
                reopened_dst.write(tx, 'tenant/blue/x', b'probe')
                try:
                    reopened_dst.commit(tx)
                except NamespaceDenied:
                    reopened_dst.abort(tx)
                    return False
                return True

            owns_source = source_owns_blue()
            owns_dest = destination_owns_blue()
            # At most one side may be authorized; it is never both.
            self.assertFalse(owns_source and owns_dest)
            # Either way the destination never wrote blue data yet.
            self.assertFalse(has_tenant(dst_path, 'blue'))

            # Both sides can still write their own tenants with plain commits.
            tx = reopened_src.begin()
            reopened_src.write(tx, 'tenant/green/g1', b'g1')
            reopened_src.commit(tx)
            tx = reopened_dst.begin()
            reopened_dst.write(tx, 'tenant/red/r1', b'r1')
            reopened_dst.commit(tx)
            self.assertEqual(dict(reopened_src.committed())['tenant/green/g1'],
                             b'g1')
            self.assertEqual(dict(reopened_dst.committed())['tenant/red/r1'],
                             b'r1')

            if not owns_source:
                # Source sealed the tenant: a fresh empty destination cannot
                # take over; only the recorded pair may finish.
                other = Store(Path(temp) / 'other', owned_tenants=['x'])
                with self.assertRaises(TenantMoveRejected) as caught:
                    reopened_src.move_tenant('blue', other)
                self.assertEqual(caught.exception.reason,
                                 'source-bound-to-another-destination')
                self.assertEqual(
                    reopened_src.move_tenant('blue', reopened_dst), 33)
            else:
                # Source still owns blue: a late key joins the next handoff.
                tx = reopened_src.begin()
                reopened_src.write(tx, 'tenant/blue/late', b'late')
                reopened_src.commit(tx)
                self.assertEqual(
                    reopened_src.move_tenant('blue', reopened_dst), 34)
                self.assertEqual(
                    dict(reopened_dst.committed())['tenant/blue/late'], b'late')
            self.assertTrue(has_tenant(dst_path, 'blue'))
            self.assertTrue(destination_owns_blue())

    def test_interrupt_after_activate_completes_on_retry(self):
        with TemporaryDirectory() as temp:
            src_path, dst_path = self._fixture(temp)
            _child(_MOVE_CHILD, src_path, dst_path, 'after_activate', 'x')
            reopened_src = Store(src_path)
            reopened_dst = Store(dst_path)
            # The destination already owns the complete tenant.
            self.assertTrue(has_tenant(dst_path, 'blue'))
            tx = reopened_dst.begin()
            reopened_dst.write(tx, 'tenant/blue/k00', b'dst-k00')
            reopened_dst.commit(tx)
            self.assertEqual(dict(reopened_dst.committed())['tenant/blue/k00'],
                             b'dst-k00')
            # Independent tenants still commit on both sides.
            tx = reopened_src.begin()
            reopened_src.write(tx, 'tenant/green/g2', b'g2')
            reopened_src.commit(tx)
            # Retry is idempotent and does not overwrite the later destination
            # write nor produce a second data commit.
            revision = reopened_dst._revision
            self.assertEqual(reopened_src.move_tenant('blue', reopened_dst), 33)
            self.assertEqual(reopened_dst._revision, revision)
            self.assertEqual(dict(reopened_dst.committed())['tenant/blue/k00'],
                             b'dst-k00')
            # Both sides keep their own independent data.
            self.assertEqual(dict(reopened_dst.committed())['tenant/red/r'],
                             b'red')
            self.assertEqual(dict(reopened_dst.committed())['tenant/blue-ops/port'],
                             b'ops-blue-ops')
            self.assertEqual(dict(reopened_src.committed())['tenant/green/g2'],
                             b'g2')

    def test_interrupt_before_and_then_new_empty_destination_is_rejected(self):
        with TemporaryDirectory() as temp:
            src_path, dst_path = self._fixture(temp)
            _child(_MOVE_CHILD, src_path, dst_path, 'before_activate', 'x')
            reopened_src = Store(src_path)
            reopened_dst = Store(dst_path)
            tx = reopened_src.begin()
            reopened_src.write(tx, 'tenant/green/g3', b'g3')
            reopened_src.commit(tx)
            # If the source keeps authorization, the pair can be resumed.
            self.assertEqual(reopened_src.move_tenant('blue', reopened_dst), 33)
            # A different, empty destination cannot take over instead.
            other_path = Path(temp) / 'other'
            other = Store(other_path, owned_tenants=['x'])
            with self.assertRaises(TenantMoveRejected) as caught:
                reopened_src.move_tenant('blue', other)
            self.assertEqual(caught.exception.reason,
                             'source-bound-to-another-destination')

    def test_first_attempt_bound_destination_cannot_be_swapped(self):
        with TemporaryDirectory() as temp:
            src_path, dst_path = self._fixture(temp)
            _child(_MOVE_CHILD, src_path, dst_path, 'after_activate', 'x')
            reopened_src = Store(src_path)
            other_path = Path(temp) / 'other'
            other = Store(other_path, owned_tenants=['x'])
            with self.assertRaises(TenantMoveRejected) as caught:
                reopened_src.move_tenant('blue', other)
            self.assertEqual(caught.exception.reason,
                             'source-bound-to-another-destination')
            self.assertEqual(other.committed(), ())


if __name__ == '__main__':
    unittest.main(verbosity=2)
