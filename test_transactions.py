import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import exercise
from transactions import Store, WriteResult


class TransactionTests(unittest.TestCase):
    def test_deadlock_rolls_back_victim_and_unblocks_winner(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(exercise(Path(temp) / 'db'),
                             (WriteResult(False), WriteResult(False, 2), 2, (('A', b'old-a'), ('B', b'old-b'))))

    def test_oldest_closes_a_three_member_cycle_and_waits_for_middle(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db')
            oldest, middle, newest = (store.begin() for _ in range(3))
            for tx, key in ((oldest, 'a'), (middle, 'b'), (newest, 'c')):
                self.assertTrue(store.write(tx, key, b'initial').staged)
            self.assertEqual(store.write(middle, 'c', b'middle'), WriteResult(False))
            self.assertEqual(store.write(newest, 'a', b'newest'), WriteResult(False))
            self.assertEqual(store.write(oldest, 'b', b'oldest'), WriteResult(False, newest))
            self.assertTrue(store.write(middle, 'c', b'middle').staged)
            store.commit(middle)
            self.assertTrue(store.write(oldest, 'b', b'oldest').staged)
            store.commit(oldest)
            self.assertEqual(store.committed(), (('a', b'initial'), ('b', b'oldest'), ('c', b'middle')))

    def test_failed_commit_keeps_locks_and_leaks_no_partial_writes(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            first, second = store.begin(), store.begin()
            store.write(first, 'a', b'A')
            store.write(first, 'b', b'B')
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TRIGGER fail BEFORE INSERT ON records WHEN NEW.key='b' "
                           "BEGIN SELECT RAISE(ABORT,'write rejected'); END")
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'write rejected'):
                store.commit(first)
            self.assertEqual(store.committed(), ())
            self.assertEqual(store.write(second, 'a', b'new'), WriteResult(False))
            store.abort(first)
            self.assertTrue(store.write(second, 'a', b'new').staged)
            store.commit(second)
            self.assertEqual(store.committed(), (('a', b'new'),))
