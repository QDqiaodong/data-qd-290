"""Acceptance scenarios for conditional, protected batches."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import (
    BatchFull,
    BatchMismatch,
    DeadlockVictim,
    Store,
    WriteResult,
)


def external_rows(path):
    with closing(sqlite3.connect(path)) as db:
        return tuple(db.execute('SELECT key, data FROM records ORDER BY key'))


class ProtectedBatchTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Scenario 1: blocker chain, idle-key protection, single attemptable
    # ------------------------------------------------------------------
    def test_blocker_chain_governs_protection_and_only_independent_batch_runs(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            head, tail, other = store.begin(), store.begin(), store.begin()

            self.assertTrue(store.write(head, 'B', b'head-b').staged)
            self.assertTrue(store.write(tail, 'C', b'tail-c').staged)
            # head waits on tail through C; A is idle.
            self.assertEqual(store.write(head, 'C', b'head-c'), WriteResult(False))

            t1 = store.submit_batch({'A': b'batch-a', 'B': b'batch-b'},
                                    expect={'B': b'head-b', 'R': None})
            t2 = store.submit_batch({'A': b'two-a'})
            t3 = store.submit_batch({'Z': b'only-z'}, expect={'R': None})
            t4 = store.submit_batch({'R': b'four-r'})

            # An unrelated old transaction cannot take the idle protected key A.
            self.assertEqual(store.write(other, 'A', b'other-a'), WriteResult(False))

            # Only the batch that merely reads the shared condition can run.
            self.assertEqual(store.advance_batch(), t3)
            self.assertEqual(external_rows(path), (('Z', b'only-z'),))
            self.assertIsNone(store.advance_batch())

            # tail is on the blocker chain (holds C, which head waits on), so
            # its write to the idle protected key A may stage.
            self.assertTrue(store.write(tail, 'A', b'tail-a').staged)
            store.commit(tail)
            # head retries its pending key, takes it, and commits.
            self.assertTrue(store.write(head, 'C', b'head-c').staged)
            store.commit(head)

            # The unrelated transaction is still not on any blocker chain.
            self.assertEqual(store.write(other, 'A', b'other-a'), WriteResult(False))
            self.assertIn(t1, store._batches)
            store.abort(other)

    # ------------------------------------------------------------------
    # Scenario 2: SQLite failure, pause/resume, then mismatch
    # ------------------------------------------------------------------
    def _build_freed_chain(self, store):
        head, tail, other = store.begin(), store.begin(), store.begin()
        store.write(head, 'B', b'head-b')
        store.write(tail, 'C', b'tail-c')
        store.write(head, 'C', b'head-c')
        t1 = store.submit_batch({'A': b'batch-a', 'B': b'batch-b'},
                                expect={'B': b'head-b', 'R': None})
        t2 = store.submit_batch({'A': b'two-a'})
        t3 = store.submit_batch({'Z': b'only-z'}, expect={'R': None})
        t4 = store.submit_batch({'R': b'four-r'})
        store.write(other, 'A', b'other-a')
        self.assertEqual(store.advance_batch(), t3)
        store.write(tail, 'A', b'tail-a')
        store.commit(tail)
        store.write(head, 'C', b'head-c')
        store.commit(head)
        return head, tail, other, (t1, t2, t3, t4)

    def test_sqlite_failure_pauses_ticket_and_rolls_back_everything(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            head, tail, other, tickets = self._build_freed_chain(store)
            t1, t2, _t3, t4 = tickets
            store.abort(other)

            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE fault_log (note TEXT)')
                db.execute(
                    "CREATE TRIGGER fail_b INSERT ON records WHEN NEW.key='B' "
                    "BEGIN "
                    "INSERT INTO fault_log VALUES ('saw B'); "
                    "SELECT RAISE(ABORT,'write rejected'); END")
                db.execute(
                    "CREATE TRIGGER fail_b_up UPDATE OF data ON records WHEN NEW.key='B' "
                    "BEGIN "
                    "INSERT INTO fault_log VALUES ('saw B'); "
                    "SELECT RAISE(ABORT,'write rejected'); END")

            with self.assertRaisesRegex(sqlite3.Error, 'write rejected'):
                store.advance_batch()

            # The batch's own first target key A must not be visible; the
            # fault marker rolled back with the failed SQLite transaction.
            # Legacy rows A/B/C/Z from head and tail remain committed.
            self.assertEqual(external_rows(path), (
                ('A', b'tail-a'), ('B', b'head-b'),
                ('C', b'head-c'), ('Z', b'only-z')))
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(tuple(db.execute('SELECT * FROM fault_log')), ())

            # Overlapping tickets remain blocked; the paused ticket still
            # protects its keys; an independent batch can still commit.
            self.assertIsNone(store.advance_batch())
            independent = store.submit_batch({'Q': b'independent'})
            self.assertEqual(store.advance_batch(), independent)
            self.assertEqual(external_rows(path), (
                ('A', b'tail-a'), ('B', b'head-b'), ('C', b'head-c'),
                ('Q', b'independent'), ('Z', b'only-z')))

            with closing(sqlite3.connect(path)) as db, db:
                db.execute('DROP TRIGGER fail_b')
                db.execute('DROP TRIGGER fail_b_up')
            store.resume_batch(t1)
            self.assertEqual(store.advance_batch(), t1)
            self.assertEqual(store.advance_batch(), t2)
            self.assertEqual(store.advance_batch(), t4)
            self.assertIsNone(store.advance_batch())
            self.assertEqual(external_rows(path), (
                ('A', b'two-a'),
                ('B', b'batch-b'),
                ('C', b'head-c'),
                ('Q', b'independent'),
                ('R', b'four-r'),
                ('Z', b'only-z'),
            ))

    def test_mismatch_terminates_ticket_but_keeps_committed_rows(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            # Start from the committed rows the earlier successful run left.
            with closing(sqlite3.connect(path)) as db, db:
                db.executemany('INSERT INTO records VALUES (?,?)', (
                    ('A', b'two-a'), ('B', b'batch-b'), ('R', b'four-r'),
                    ('Z', b'only-z')))

            # Rerun the same head/tail lock chain: head holds B before the new
            # batch is registered, so it is a real blocker-chain member.
            head, tail = store.begin(), store.begin()
            store.write(head, 'B', b'changed-b')
            store.write(tail, 'C', b'tail-c')
            store.write(head, 'C', b'head-c')  # head waits on tail

            t1 = store.submit_batch({'A': b'new-a', 'B': b'new-b'},
                                    expect={'B': b'head-b', 'R': None})
            t2 = store.submit_batch({'A': b'again-a'})

            store.commit(tail)
            store.write(head, 'C', b'head-c')
            store.commit(head)  # commits the other B bytes

            before = external_rows(path)
            with self.assertRaises(BatchMismatch) as caught:
                store.advance_batch()
            mismatch = caught.exception
            self.assertEqual(mismatch.ticket, t1)
            self.assertEqual(mismatch.key, 'B')
            self.assertEqual(mismatch.expected, b'head-b')
            self.assertEqual(mismatch.actual, b'changed-b')
            self.assertEqual(external_rows(path), before)
            self.assertNotIn(t1, store._batches)

            # Later conflicting tickets can continue; t2 writes A.
            self.assertEqual(store.advance_batch(), t2)
            self.assertIsNone(store.advance_batch())
            self.assertEqual(external_rows(path), (
                ('A', b'again-a'), ('B', b'changed-b'), ('C', b'head-c'),
                ('R', b'four-r'), ('Z', b'only-z'),
            ))

    def test_cancel_releases_protection_for_old_writes(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            head, tail, other, tickets = self._build_freed_chain(store)
            t1, t2, t3, t4 = tickets
            store.abort(other)
            blocker = store.begin()
            self.assertEqual(store.write(blocker, 'A', b'blocked'), WriteResult(False))
            store.cancel_batch(t1)
            store.cancel_batch(t2)
            # t4 still protects R, but A is no longer protected.
            self.assertTrue(store.write(blocker, 'A', b'blocked').staged)
            store.commit(blocker)
            # A formerly protected key is now writable after cancellation;
            # legacy B/C from head and tail remain untouched.
            self.assertEqual(external_rows(path), (
                ('A', b'blocked'), ('B', b'head-b'),
                ('C', b'head-c'), ('Z', b'only-z')))
            store.cancel_batch(t4)

    def test_resume_and_cancel_argument_rules(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            ticket = store.submit_batch({'A': b'a'})
            with self.assertRaises(ValueError):
                store.resume_batch(ticket)
            with self.assertRaises(KeyError):
                store.resume_batch(ticket + 99)
            with self.assertRaises(KeyError):
                store.cancel_batch(ticket + 99)
            store.cancel_batch(ticket)
            with self.assertRaises(KeyError):
                store.cancel_batch(ticket)

    # ------------------------------------------------------------------
    # Scenario 3: stale blocker-chain eligibility
    # ------------------------------------------------------------------
    def test_leaving_the_blocker_chain_loses_the_protection_exception(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            head, tail = store.begin(), store.begin()
            store.write(head, 'B', b'head-b')
            store.write(tail, 'C', b'tail-c')
            store.write(head, 'C', b'head-c')  # head waits on tail
            # The batch needs B plus two idle keys; tail's C is not a batch
            # key, so tail reaches the exemption only through head's wait edge.
            store.submit_batch({'A': b'batch-a', 'D': b'batch-d'},
                               expect={'B': b'head-b'})
            self.assertEqual(store._protection_chain(), {head, tail})

            # tail can take idle A while the chain is live.
            self.assertTrue(store.write(tail, 'A', b'tail-a').staged)
            store.abort(head)
            store.abort(tail)

            # Rerun the same head/tail shape. No old transaction holds any
            # batch key now, so no blocker-chain seed exists at all.
            head2, tail2 = store.begin(), store.begin()
            store.write(tail2, 'C', b'tail2-c')
            self.assertEqual(store._protection_chain(), set())
            # head2 waits on tail's unprotected C just like the original head.
            self.assertEqual(store.write(head2, 'C', b'head2-c'),
                             WriteResult(False))
            # tail2 cannot take the idle protected key D without an exemption.
            self.assertEqual(store.write(tail2, 'D', b'x'), WriteResult(False))
            # Its pending key is now D, and retrying its own unprotected C is
            # refused under the original pending-key rule.
            with self.assertRaises(ValueError):
                store.write(tail2, 'C', b'tail2-c2')
            store.abort(head2)
            store.abort(tail2)

    def test_side_branch_keeps_tail_on_the_chain_after_head_leaves(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            head, tail, side = store.begin(), store.begin(), store.begin()
            store.write(head, 'B', b'head-b')
            store.write(tail, 'C', b'tail-c')
            store.write(head, 'C', b'head-c')  # head waits on tail
            # side holds another key the batch depends on, and also waits on
            # tail's C, so it becomes a second branch into tail.
            store.write(side, 'B', b'side-b')  # waits: head holds B
            store.submit_batch({'A': b'batch-a'}, expect={'B': b'head-b'})

            self.assertTrue(store.write(tail, 'A', b'tail-a').staged)
            store.abort(head)  # head leaves; B becomes idle, side keeps waiting
            # tail still blocks side, and side is still tied to batch key B.
            self.assertTrue(store.write(tail, 'A', b'tail-a2').staged)
            # side's pending B retry now hits idle but protected B, so it waits.
            self.assertEqual(store.write(side, 'B', b'side-b'), WriteResult(False))
            store.abort(side)
            store.abort(tail)

    # ------------------------------------------------------------------
    # Scenario 3: legacy deadlock while batch protection is active
    # ------------------------------------------------------------------
    def test_legacy_deadlock_under_active_protection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            x, y, protected_holder = store.begin(), store.begin(), store.begin()
            store.write(x, 'X', b'x')
            store.write(y, 'Y', b'y')
            store.write(protected_holder, 'P', b'p')
            # A batch protects idle key A and condition key P (held by holder).
            store.submit_batch({'A': b'batch-a'}, expect={'P': b'p'})

            wait_x = store.write(x, 'Y', b'x-y')
            wait_y = store.write(y, 'X', b'y-x')
            self.assertEqual(wait_x, WriteResult(False))
            self.assertEqual(wait_y, WriteResult(False, 2))
            # The loser keeps its pending retry key until the deadlock is
            # resolved by retrying the winning transaction.
            # Victim id and retained visibility on every later call.
            with self.assertRaises(DeadlockVictim):
                store.commit(y)
            with self.assertRaises(DeadlockVictim):
                store.write(y, 'Z', b'z')
            # Nothing durable, including no partial batch/legacy writes.
            self.assertEqual(external_rows(path), ())
            store.abort(y)  # acknowledge victim

            # x finishes its pending key; protection never made it a victim.
            self.assertTrue(store.write(x, 'Y', b'x-y').staged)
            store.commit(x)
            self.assertEqual(external_rows(path), (('X', b'x'), ('Y', b'x-y')))

            # The protected holder is on the blocker chain (holds condition P),
            # so it can take the idle protected key A.
            self.assertTrue(store.write(protected_holder, 'A', b'holder-a').staged)
            store.abort(protected_holder)

    def test_grant_after_cycle_break_still_obeys_idle_protection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            a, b = store.begin(), store.begin()
            store.write(a, 'X', b'x')
            store.write(b, 'Y', b'y')
            # The batch protects Y; b is its current old holder and seeds the
            # blocker chain, while a is not on that chain.
            store.submit_batch({'Y': b'batch-y'})

            self.assertEqual(store.write(a, 'Y', b'a-y'), WriteResult(False))
            # Closing the cycle sacrifices b (newest) and frees Y; that write
            # is where the victim id is reported.
            self.assertEqual(store.write(b, 'X', b'b-x'), WriteResult(False, 2))
            self.assertEqual(store._owners, {'X': a})
            # Y is now idle but still protected and a has no exemption, so the
            # grant is withheld even though the deadlock itself was resolved.
            self.assertEqual(store.write(a, 'Y', b'a-y'), WriteResult(False))
            self.assertEqual(store._open[a].waiting, 'Y')
            with self.assertRaises(ValueError):
                store.commit(a)
            # The original victim report stays visible on b's own calls.
            with self.assertRaises(DeadlockVictim):
                store.commit(b)
            self.assertEqual(external_rows(path), ())  # no partial durability
            store.abort(b)  # acknowledge the deadlock victim
            store.abort(a)

    # ------------------------------------------------------------------
    # Registration limits and validation
    # ------------------------------------------------------------------
    def test_registration_limits_and_validation(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            with self.assertRaises(ValueError):
                store.submit_batch({})
            with self.assertRaises(ValueError):
                store.submit_batch({'': b'a'})
            with self.assertRaises(ValueError):
                store.submit_batch({1: b'a'})
            with self.assertRaises(ValueError):
                store.submit_batch({'A': 'not bytes'})
            with self.assertRaises(ValueError):
                store.submit_batch({'A': b'a'}, expect={'A': 'nope'})
            with self.assertRaises(ValueError):
                store.submit_batch({'A': b'a'}, expect={'X' * 257: None})
            with self.assertRaises(ValueError):
                store.submit_batch({'k%d' % i: b'a' for i in range(33)})
            big = b'x' * (64 * 1024 + 1)
            with self.assertRaises(ValueError):
                store.submit_batch({'A': big})
            with self.assertRaises(ValueError):
                store.submit_batch({'A': b'a'}, expect={'B': big})
            with self.assertRaises(ValueError):
                store.submit_batch({'a': b'x' * 200_000, 'b': b'y' * 60_000})
            with self.assertRaises(ValueError):
                store.submit_batch({'A': b'a'}, expect={'k%d' % i: None for i in range(33)})

            tickets = [store.submit_batch({'K%03d' % i: b'v'}) for i in range(128)]
            self.assertEqual(len(tickets), 128)
            with self.assertRaises(BatchFull):
                store.submit_batch({'overflow': b'v'})
            # Paused tickets still occupy a slot.
            store._batches[tickets[0]].paused = True
            with self.assertRaises(BatchFull):
                store.submit_batch({'overflow': b'v'})
            store.cancel_batch(tickets[0])
            last = store.submit_batch({'overflow': b'v'})
            self.assertIsInstance(last, int)
            self.assertEqual(len(store._batches), 128)

    def test_registration_freezes_input(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            writes = {'A': b'before'}
            expect = {'R': None}
            ticket = store.submit_batch(writes, expect=expect)
            writes['A'] = b'after'
            writes['B'] = b'extra'
            expect['R'] = b'changed'
            batch = store._batches[ticket]
            self.assertEqual(batch.writes, {'A': b'before'})
            self.assertEqual(batch.expect, {'R': None})
            store.cancel_batch(ticket)

    def test_read_only_condition_sharing_is_independent(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            t1 = store.submit_batch({'A': b'a'}, expect={'R': None})
            t2 = store.submit_batch({'B': b'b'}, expect={'R': None})
            t3 = store.submit_batch({'C': b'c'}, expect={'R': b'known'})
            self.assertEqual(store.advance_batch(), t1)
            self.assertEqual(store.advance_batch(), t2)
            with self.assertRaises(BatchMismatch) as caught:
                store.advance_batch()
            self.assertEqual(caught.exception.key, 'R')
            self.assertEqual(external_rows(path), (('A', b'a'), ('B', b'b')))

    def test_mismatch_reports_first_key_in_python_order(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('INSERT INTO records VALUES (?,?)', ('a', b'x'))
                db.execute('INSERT INTO records VALUES (?,?)', ('b', b'y'))
            ticket = store.submit_batch({'w': b'w'},
                                        expect={'a': b'other', 'b': b'other'})
            with self.assertRaises(BatchMismatch) as caught:
                store.advance_batch()
            self.assertEqual(caught.exception.ticket, ticket)
            self.assertEqual(caught.exception.key, 'a')
            self.assertEqual(caught.exception.expected, b'other')
            self.assertEqual(caught.exception.actual, b'x')
            self.assertEqual(external_rows(path), (('a', b'x'), ('b', b'y')))
            self.assertNotIn(ticket, store._batches)


if __name__ == '__main__':
    unittest.main(verbosity=2)
