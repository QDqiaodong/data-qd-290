"""Acceptance scenarios and unit tests for change log, snapshots and replicas."""
import sqlite3
import tracemalloc
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import (
    ChangeGap,
    Replica,
    SnapshotBusy,
    Store,
)


def raw_connect(path):
    return sqlite3.connect(path)


def make_legacy_db(path, rows):
    """A database written before the change-log upgrade (records table only)."""
    with closing(raw_connect(path)) as db, db:
        db.execute('CREATE TABLE records (key TEXT PRIMARY KEY, data BLOB NOT NULL)')
        db.executemany('INSERT INTO records VALUES (?,?)', rows)


def drive(store):
    """Advance eligible batches until none can proceed."""
    while True:
        ticket = store.advance_batch()
        if ticket is None:
            return


def drain(store, replica, limit=1):
    """Run replica steps until idle; return the sequence of outcomes."""
    outcomes = []
    while True:
        outcome = replica.step(store, limit=limit)
        outcomes.append(outcome)
        if outcome == 'idle':
            return outcomes


class ScenarioOneTests(unittest.TestCase):
    def test_gap_after_retention_trims_a_partially_read_revision(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'master.db'
            replica_path = Path(temp) / 'replica.db'
            make_legacy_db(master_path, (
                ('A', b'a0'), ('B', b'b0'), ('Z', b'z0')))
            store = Store(master_path, retained_commits=2)
            self.assertEqual(store._revision, 0)
            replica = Replica(replica_path)

            # New replica builds from a snapshot; one page per step, limit 1.
            outcomes = []
            while True:
                outcome = replica.step(store, limit=1)
                outcomes.append(outcome)
                if outcome == 'idle':
                    break
            self.assertEqual(outcomes, ['partial', 'partial', 'published', 'idle'])
            self.assertEqual(
                replica.read(['A', 'B', 'Z']),
                (0, {'A': b'a0', 'B': b'b0', 'Z': b'z0'}))

            # Revision 1: legacy transaction, A overwritten and C added.
            tx = store.begin()
            self.assertTrue(store.write(tx, 'A', b'a1').staged)
            self.assertTrue(store.write(tx, 'C', b'c1').staged)
            store.commit(tx)

            # One page of revision 1 only: published view stays at revision 0.
            self.assertEqual(replica.step(store, limit=1), 'partial')
            self.assertEqual(replica.read(['A', 'B', 'C', 'Z'])[0], 0)
            self.assertIsNone(replica.read(['C'])[1]['C'])

            # Revision 2: conditional batch modifies B.
            ticket = store.submit_batch({'B': b'b2'})
            drive(store)
            # Revision 3: legacy transaction modifies Z.
            tx = store.begin()
            store.write(tx, 'Z', b'z3')
            store.commit(tx)
            self.assertEqual(store._revision, 3)

            # Retention 2 keeps only revisions 2 and 3.
            with closing(raw_connect(master_path)) as db:
                kept = tuple(r[0] for r in db.execute(
                    'SELECT DISTINCT revision FROM changes ORDER BY revision'))
            self.assertEqual(kept, (2, 3))

            # The second page of revision 1 is now a documented gap.
            with self.assertRaises(ChangeGap) as caught:
                store.read_change(0, offset=1, limit=1)
            gap = caught.exception
            self.assertEqual((gap.after, gap.oldest), (0, 2))

            # The replica's in-flight increment dies with 'gap'; external
            # readers still see revision 0.
            self.assertEqual(replica.step(store, limit=1), 'gap')
            revision, values = replica.read(['A', 'B', 'C', 'Z'])
            self.assertEqual(revision, 0)
            self.assertEqual(values, {
                'A': b'a0', 'B': b'b0', 'C': None, 'Z': b'z0'})


class ScenarioTwoTests(unittest.TestCase):
    def test_snapshot_rebuild_tracks_a_moving_master_and_reopens(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'master.db'
            replica_path = Path(temp) / 'replica.db'
            make_legacy_db(master_path, (
                ('A', b'a0'), ('B', b'b0'), ('Z', b'z0')))
            store = Store(master_path, retained_commits=2)
            replica = Replica(replica_path)
            drain(store, replica)  # publishes revision 0

            tx = store.begin()
            store.write(tx, 'A', b'a1')
            store.write(tx, 'C', b'c1')
            store.commit(tx)
            t = store.submit_batch({'B': b'b2'})
            self.assertEqual(store.advance_batch(), t)
            tx = store.begin()
            store.write(tx, 'Z', b'z3')
            store.commit(tx)

            # Skip revisions 1..3: the replica must hit a gap and start a
            # snapshot rebuild of revision 3 (4 keys, one page per step).
            self.assertEqual(replica.step(store, limit=1), 'gap')
            self.assertEqual(replica.step(store, limit=1), 'partial')
            # Only the first snapshot page is in flight; readers keep rev 0.
            self.assertEqual(replica.read(['A', 'B', 'C', 'Z'])[0], 0)

            # Master keeps committing between two snapshot pages.
            t4 = store.submit_batch({'AA': b'aa4', 'B': b'b4'})
            self.assertEqual(store.advance_batch(), t4)
            tx = store.begin()
            store.write(tx, 'A', b'a5')
            store.commit(tx)
            tx = store.begin()
            store.write(tx, 'Z', b'z6')
            store.commit(tx)
            self.assertEqual(store._revision, 6)

            # Finish the rebuild; snapshot is pinned at revision 3.
            outcomes = [replica.step(store, limit=1) for _ in range(3)]
            self.assertEqual(outcomes, ['partial', 'partial', 'published'])
            revision, values = replica.read(['A', 'AA', 'B', 'C', 'Z'])
            self.assertEqual(revision, 3)
            self.assertEqual(values, {
                'A': b'a1',   # last write from revision 1
                'AA': None,   # inserted by revision 4: absent in snapshot 3
                'B': b'b2',   # last write from revision 2
                'C': b'c1',   # revision 1
                'Z': b'z3',   # revision 3
            })

            # Revision 4 is trimmed (retention 2 keeps 5 and 6): another gap,
            # then a full rebuild publishes revision 6.
            with self.assertRaises(ChangeGap) as caught:
                store.read_change(3)
            self.assertEqual((caught.exception.after, caught.exception.oldest), (3, 5))
            self.assertEqual(replica.step(store, limit=1), 'gap')
            snapshot_outcomes = []
            while True:
                outcome = replica.step(store, limit=1)
                snapshot_outcomes.append(outcome)
                if outcome == 'published':
                    break
            self.assertEqual(snapshot_outcomes[0], 'partial')
            self.assertEqual(replica.read(['A', 'AA', 'B', 'C', 'Z']),
                             (6, {'A': b'a5', 'AA': b'aa4', 'B': b'b4',
                                  'C': b'c1', 'Z': b'z6'}))

            # Revision 7 spans two keys: page 1 keeps rev 6 visible, page 2
            # publishes rev 7.
            tx = store.begin()
            store.write(tx, 'Q', b'q7')
            store.write(tx, 'R', b'r7')
            store.commit(tx)
            self.assertEqual(replica.step(store, limit=1), 'partial')
            self.assertEqual(replica.read(['Q']), (6, {'Q': None}))
            self.assertEqual(replica.step(store, limit=1), 'published')
            self.assertEqual(replica.read(['Q', 'R']),
                             (7, {'Q': b'q7', 'R': b'r7'}))
            self.assertEqual(replica.step(store, limit=1), 'idle')

            # Reopen: resume from the last actually published revision.
            replica.close()
            with self.assertRaises(ValueError):
                replica.step(store)
            reopened = Replica(replica_path)
            self.assertEqual(reopened.read(['A', 'AA', 'B', 'C', 'Z', 'Q', 'R']),
                             (7, {'A': b'a5', 'AA': b'aa4', 'B': b'b4',
                                  'C': b'c1', 'Z': b'z6',
                                  'Q': b'q7', 'R': b'r7'}))
            self.assertEqual(reopened.step(store), 'idle')

            # One more revision streams in incrementally after reopen.
            tx = store.begin()
            store.write(tx, 'A', b'a8')
            store.commit(tx)
            self.assertEqual(reopened.step(store), 'published')
            self.assertEqual(reopened.read(['A']), (8, {'A': b'a8'}))
            self.assertEqual(reopened.step(store), 'idle')
            reopened.close()
            Replica(replica_path).close()  # close() may repeat

    def test_empty_master_publishes_revision_zero(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'master.db')
            replica = Replica(Path(temp) / 'replica.db')
            self.assertEqual(replica.step(store), 'published')
            self.assertEqual(replica.read(['x']), (0, {'x': None}))
            self.assertEqual(replica.step(store), 'idle')
            replica.close()


class ScenarioThreeTests(unittest.TestCase):
    def _second_key_trigger(self, path, key):
        # Trigger bodies cannot bind parameters; key is a test constant.
        quoted = key.replace("'", "''")
        with closing(raw_connect(path)) as db, db:
            db.execute(
                "CREATE TRIGGER reject_second BEFORE INSERT ON records "
                "WHEN NEW.key='%s' "
                "BEGIN SELECT RAISE(ABORT,'fault'); END" % quoted)
            db.execute(
                "CREATE TRIGGER reject_second_up BEFORE UPDATE ON records "
                "WHEN NEW.key='%s' "
                "BEGIN SELECT RAISE(ABORT,'fault'); END" % quoted)

    def test_failed_writes_on_both_paths_leave_the_change_log_untouched(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'master.db'
            make_legacy_db(master_path, (('A', b'a0'), ('B', b'b0')))
            store = Store(master_path)
            self.assertEqual(store._revision, 0)

            # Legacy transaction fails while writing its second key.
            self._second_key_trigger(master_path, 'B')
            tx = store.begin()
            store.write(tx, 'A', b'a1')
            store.write(tx, 'B', b'b1')
            with self.assertRaises(sqlite3.Error):
                store.commit(tx)
            self.assertEqual(store._revision, 0)
            self.assertEqual(store.committed(), (('A', b'a0'), ('B', b'b0')))
            # The transaction survives and retries successfully: exactly one
            # adjacent revision is produced.
            with closing(raw_connect(master_path)) as db, db:
                db.execute('DROP TRIGGER reject_second')
                db.execute('DROP TRIGGER reject_second_up')
            store.commit(tx)
            self.assertEqual(store._revision, 1)
            self.assertEqual(store.committed(), (('A', b'a1'), ('B', b'b1')))

            # Conditional batch fails on its second key; ticket stays paused.
            self._second_key_trigger(master_path, 'B')
            before = store.committed()
            ticket = store.submit_batch({'A': b'a2', 'B': b'b2'})
            with self.assertRaises(sqlite3.Error):
                store.advance_batch()
            self.assertEqual(store._revision, 1)
            self.assertEqual(store.committed(), before)
            with closing(raw_connect(master_path)) as db, db:
                db.execute('DROP TRIGGER reject_second')
                db.execute('DROP TRIGGER reject_second_up')
            store.resume_batch(ticket)
            self.assertEqual(store.advance_batch(), ticket)
            self.assertEqual(store._revision, 2)
            self.assertIsNone(store.advance_batch())
            self.assertEqual(store.committed(), (('A', b'a2'), ('B', b'b2')))
            # The change log carries one full adjacent revision per success.
            with closing(raw_connect(master_path)) as db:
                revisions = tuple(db.execute(
                    'SELECT revision, nrows FROM revisions ORDER BY revision'))
                changes = tuple(db.execute(
                    'SELECT revision, key, data FROM changes ORDER BY revision, key'))
            self.assertEqual(revisions, ((1, 2), (2, 2)))
            self.assertEqual(changes, (
                (1, 'A', b'a1'), (1, 'B', b'b1'),
                (2, 'A', b'a2'), (2, 'B', b'b2')))

    def test_large_snapshot_stays_under_four_mebibytes_of_python_memory(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'master.db'
            replica_path = Path(temp) / 'replica.db'
            store = Store(master_path)
            payload = b'k' * (16 * 1024)
            # Each commit holds at most 32 keys; 384 rows over 12 commits.
            for batch_index in range(12):
                tx = store.begin()
                for row in range(32):
                    index = batch_index * 32 + row
                    store.write(tx, 'key-%03d' % index,
                                payload + index.to_bytes(2, 'big'))
                store.commit(tx)
            self.assertEqual(store._revision, 12)
            last_keys = ['key-380', 'key-381', 'key-382', 'key-383']

            replica = Replica(replica_path)
            tracemalloc.start()
            while True:
                outcome = replica.step(store, limit=4)
                if outcome == 'published':
                    break
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.assertLess(peak, 4 * 1024 * 1024, peak)

            revision, values = replica.read(last_keys)
            self.assertEqual(revision, 12)
            for index, key in zip(range(380, 384), last_keys):
                self.assertEqual(values[key], payload + index.to_bytes(2, 'big'))
            self.assertEqual(replica.step(store, limit=4), 'idle')

            # Snapshot slot released: the master opens the next snapshot.
            snapshot = store.open_snapshot()
            self.assertEqual(snapshot.revision, 12)
            snapshot.close()
            again = store.open_snapshot()
            rows, done = again.next_page(limit=32)
            self.assertEqual(len(rows), 32)
            self.assertFalse(done)
            again.close()
            again.close()  # idempotent
            replica.close()


class ChangeLogTests(unittest.TestCase):
    def test_paging_order_and_done_flag(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db')
            tx = store.begin()
            for key in ('Z', 'A', 'M'):
                store.write(tx, key, key.encode())
            store.commit(tx)
            self.assertEqual(
                store.read_change(0, offset=0, limit=2),
                (1, (('A', b'A'), ('M', b'M')), False))
            self.assertEqual(
                store.read_change(0, offset=2, limit=2),
                (1, (('Z', b'Z'),), True))
            # Calling back later stays on revision 1; no implicit advance.
            self.assertEqual(
                store.read_change(0, offset=1, limit=32),
                (1, (('M', b'M'), ('Z', b'Z')), True))
            self.assertIsNone(store.read_change(1))

    def test_read_change_argument_rules(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db')
            tx = store.begin()
            store.write(tx, 'A', b'a')
            store.write(tx, 'B', b'b')
            store.commit(tx)
            for bad_after in (-1, 1.0, True, 2):
                with self.assertRaises(ValueError):
                    store.read_change(bad_after)
            with self.assertRaises(ValueError):
                store.read_change(0, offset=-1)
            with self.assertRaises(ValueError):
                store.read_change(0, offset=1.0)
            for bad_limit in (0, 33, -1, 1.0, True):
                with self.assertRaises(ValueError):
                    store.read_change(0, limit=bad_limit)
            with self.assertRaises(ValueError):
                store.read_change(0, offset=2)       # past the revision end
            with self.assertRaises(ValueError):
                store.read_change(1, offset=1)       # no later revision
            with self.assertRaises(ValueError):
                store.read_change(1, offset=0, limit=0)

    def test_gap_detection_precedes_row_count_check(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db', retained_commits=2)
            for revision in range(1, 4):
                tx = store.begin()
                store.write(tx, 'k%d' % revision, b'v')
                store.commit(tx)
            # Revision 1 has one row, so offset 5 is invalid; gap wins.
            with self.assertRaises(ChangeGap) as caught:
                store.read_change(0, offset=5)
            self.assertEqual((caught.exception.after, caught.exception.oldest), (0, 2))
            self.assertEqual(store.read_change(1, limit=1)[0], 2)

    def test_retention_defaults_and_reopen_rules(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db.db'
            with self.assertRaises(ValueError):
                Store(path, retained_commits=1)
            with self.assertRaises(ValueError):
                Store(path, retained_commits=129)
            with self.assertRaises(ValueError):
                Store(path, retained_commits=True)
            store = Store(path, retained_commits=4)
            for revision in range(6):
                tx = store.begin()
                store.write(tx, 'k%d' % revision, b'v')
                store.commit(tx)
            with closing(raw_connect(path)) as db:
                oldest = db.execute(
                    'SELECT MIN(revision) FROM changes').fetchone()[0]
            self.assertEqual(oldest, 3)
            # Omit the argument: stored setting survives reopen.
            Store(path)
            with self.assertRaises(ValueError):
                Store(path, retained_commits=5)

    def test_empty_and_failed_commits_make_no_revision(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db')
            identity = store.begin()
            store.abort(identity)
            self.assertEqual(store._revision, 0)
            self.assertIsNone(store.read_change(0))
            # Staging then aborting also leaves revision 0 behind.
            identity = store.begin()
            store.write(identity, 'A', b'a')
            store.abort(identity)
            self.assertEqual(store._revision, 0)
            self.assertEqual(store.committed(), ())

    def test_external_reader_sees_changes_and_can_inject_faults(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db.db'
            store = Store(path)
            tx = store.begin()
            store.write(tx, 'A', b'a')
            store.commit(tx)
            with closing(raw_connect(path)) as db:
                self.assertEqual(
                    tuple(db.execute('SELECT key, data FROM changes')),
                    (('A', b'a'),))


class SnapshotTests(unittest.TestCase):
    def test_snapshot_pins_a_revision_across_commits_and_trimming(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db', retained_commits=2)
            tx = store.begin()
            for key, value in (('A', b'a0'), ('B', b'b0')):
                store.write(tx, key, value)
            store.commit(tx)
            snapshot = store.open_snapshot()
            self.assertEqual(snapshot.revision, 1)
            with self.assertRaises(SnapshotBusy):
                store.open_snapshot()
            page1, done = snapshot.next_page(limit=1)
            self.assertEqual((page1, done), ((('A', b'a0'),), False))

            for revision in range(2, 6):
                tx = store.begin()
                store.write(tx, 'A', ('a%d' % revision).encode())
                store.write(tx, 'C%d' % revision, b'c')
                store.commit(tx)
            # Revision 1 and its changes have been trimmed out of the log.
            with self.assertRaises(ChangeGap):
                store.read_change(0)
            page2, done = snapshot.next_page(limit=32)
            self.assertEqual((page2, done), ((('B', b'b0'),), True))
            with self.assertRaises(ValueError):
                snapshot.next_page()
            # The slot is free once the last page was delivered.
            next_snapshot = store.open_snapshot()
            self.assertEqual(next_snapshot.revision, 5)
            next_snapshot.close()

    def test_empty_snapshot_and_explicit_close(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db')
            snapshot = store.open_snapshot()
            self.assertEqual(snapshot.revision, 0)
            self.assertEqual(snapshot.next_page(), ((), True))
            with self.assertRaises(ValueError):
                snapshot.next_page()
            other = store.open_snapshot()
            other.close()
            other.close()
            third = store.open_snapshot()
            self.assertEqual(third.next_page(limit=1), ((), True))

    def test_snapshot_limit_validation(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db.db')
            snapshot = store.open_snapshot()
            for bad in (0, 33, True, 1.0):
                with self.assertRaises(ValueError):
                    snapshot.next_page(bad)
            snapshot.close()


class ReplicaRuleTests(unittest.TestCase):
    def test_read_validation_and_closed_state(self):
        with TemporaryDirectory() as temp:
            replica = Replica(Path(temp) / 'r.db')
            store = Store(Path(temp) / 'm.db')
            self.assertIsNone(replica.read(['A']))
            with self.assertRaises(ValueError):
                replica.read([])
            with self.assertRaises(ValueError):
                replica.read(['A'] * 2)
            with self.assertRaises(ValueError):
                replica.read([''])
            with self.assertRaises(ValueError):
                replica.read([1])
            with self.assertRaises(ValueError):
                replica.read('AB')
            with self.assertRaises(ValueError):
                replica.read(['A'] * 33)
            with self.assertRaises(ValueError):
                replica.step(store, limit=0)
            with self.assertRaises(ValueError):
                replica.step(store, limit=33)
            replica.close()
            with self.assertRaises(ValueError):
                replica.read(['A'])
            with self.assertRaises(ValueError):
                replica.step(store)
            replica.close()

    def test_interrupted_first_publish_restarts_on_reopen(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'm.db'
            replica_path = Path(temp) / 'r.db'
            store = Store(master_path)
            tx = store.begin()
            store.write(tx, 'A', b'a1')
            store.write(tx, 'B', b'b1')
            store.commit(tx)
            replica = Replica(replica_path)
            self.assertEqual(replica.step(store, limit=1), 'partial')
            self.assertIsNone(replica.read(['A']))
            replica.close()
            reopened = Replica(replica_path)
            self.assertIsNone(reopened.read(['A']))
            outcomes = drain(store, reopened, limit=1)
            self.assertEqual(outcomes[-2:], ['published', 'idle'])
            self.assertEqual(reopened.read(['A']), (1, {'A': b'a1'}))
            reopened.close()

    def test_replica_sqlite_failure_keeps_published_data_and_resumes(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'm.db'
            replica_path = Path(temp) / 'r.db'
            store = Store(master_path)
            tx = store.begin()
            store.write(tx, 'base', b'v0')
            store.commit(tx)
            replica = Replica(replica_path)
            drain(store, replica)

            # Fault injected into the replica's own staging writes.
            tx = store.begin()
            store.write(tx, 'base', b'v1')
            store.write(tx, 'new', b'n1')
            store.commit(tx)
            with closing(raw_connect(replica_path)) as db, db:
                db.execute(
                    "CREATE TRIGGER stage_fault BEFORE INSERT ON stage_rows "
                    "BEGIN SELECT RAISE(ABORT,'replica fault'); END")
            with self.assertRaises(sqlite3.Error):
                replica.step(store, limit=1)
            # Published revision 1 is untouched; no half transfer survives.
            self.assertEqual(replica.read(['base', 'new']),
                             (1, {'base': b'v0', 'new': None}))
            with closing(raw_connect(replica_path)) as db, db:
                db.execute('DROP TRIGGER stage_fault')
            outcomes = drain(store, replica, limit=1)
            self.assertEqual(outcomes, ['partial', 'published', 'idle'])
            self.assertEqual(replica.read(['base', 'new']),
                             (2, {'base': b'v1', 'new': b'n1'}))
            replica.close()

    def test_incremental_updates_and_deletes_are_visible(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'm.db'
            replica_path = Path(temp) / 'r.db'
            store = Store(master_path)
            tx = store.begin()
            store.write(tx, 'A', b'a')
            store.write(tx, 'B', b'b')
            store.commit(tx)
            replica = Replica(replica_path)
            drain(store, replica)
            self.assertEqual(replica.read(('A', 'B')),
                             (1, {'A': b'a', 'B': b'b'}))
            # An upsert keeps both keys; every non-empty commit bumps revision.
            tx = store.begin()
            store.write(tx, 'A', b'a2')
            store.commit(tx)
            self.assertEqual(replica.step(store), 'published')
            self.assertEqual(replica.read(['A', 'B']),
                             (2, {'A': b'a2', 'B': b'b'}))
            self.assertEqual(replica.step(store), 'idle')
            replica.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
