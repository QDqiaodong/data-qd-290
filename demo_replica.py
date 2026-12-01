"""End-to-end acceptance walkthrough: change gaps, online rebuilds, faults."""
import sqlite3
import tracemalloc
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import ChangeGap, Replica, Store


def sync_until(replica, store, limit=1):
    outcomes = []
    while True:
        outcome = replica.step(store, limit=limit)
        outcomes.append(outcome)
        if outcome in ('idle', 'gap'):
            return outcomes


def main():
    with TemporaryDirectory() as temp:
        master_path = Path(temp) / 'master.db'
        replica_path = Path(temp) / 'replica.db'

        # Revision 0 lives in an old-format database (records table only).
        with closing(sqlite3.connect(master_path)) as db, db:
            db.execute('CREATE TABLE records '
                       '(key TEXT PRIMARY KEY, data BLOB NOT NULL)')
            db.executemany('INSERT INTO records VALUES (?,?)',
                           (('A', b'a0'), ('B', b'b0'), ('Z', b'z0')))

        store = Store(master_path, retained_commits=2)
        replica = Replica(replica_path)
        sync_until(replica, store)
        print('initial replica view      :', replica.read(['A', 'B', 'Z']))

        tx = store.begin()
        store.write(tx, 'A', b'a1')
        store.write(tx, 'C', b'c1')
        store.commit(tx)  # revision 1 (legacy)

        replica.step(store, limit=1)  # pull just one page of revision 1
        print('after one page of rev 1   :',
              replica.read(['A', 'B', 'C', 'Z']))

        ticket = store.submit_batch({'B': b'b2'})
        assert store.advance_batch() == ticket  # revision 2 (conditional)
        tx = store.begin()
        store.write(tx, 'Z', b'z3')
        store.commit(tx)  # revision 3 (legacy)

        try:
            store.read_change(0, offset=1, limit=1)
        except ChangeGap as gap:
            print('gap reading rev 1 page 2  : after=%d oldest=%d'
                  % (gap.after, gap.oldest))
        outcome = replica.step(store, limit=1)
        print('replica step after gap    :', outcome)
        print('external view during gap  :',
              replica.read(['A', 'B', 'C', 'Z']))

        # The 'gap' step already armed a snapshot rebuild; the next step
        # opens the snapshot and fetches its first page (revision 3).
        assert replica.step(store, limit=1) == 'partial'
        print('view mid snapshot rebuild :',
              replica.read(['A', 'AA', 'B', 'C', 'Z']))

        t4 = store.submit_batch({'AA': b'aa4', 'B': b'b4'})
        assert store.advance_batch() == t4  # revision 4
        tx = store.begin()
        store.write(tx, 'A', b'a5')
        store.commit(tx)  # revision 5
        tx = store.begin()
        store.write(tx, 'Z', b'z6')
        store.commit(tx)  # revision 6

        while replica.step(store, limit=1) != 'published':
            pass
        print('rebuilt revision 3 view   :',
              replica.read(['A', 'AA', 'B', 'C', 'Z']))

        try:
            store.read_change(3)
        except ChangeGap as gap:
            print('gap reading rev 4         : after=%d oldest=%d'
                  % (gap.after, gap.oldest))
        # The gap step arms another rebuild; following steps stream pages.
        assert replica.step(store, limit=1) == 'gap'
        assert replica.step(store, limit=1) == 'partial'
        while replica.step(store, limit=1) != 'published':
            pass
        print('rebuilt revision 6 view   :',
              replica.read(['A', 'AA', 'B', 'C', 'Z']))

        tx = store.begin()
        store.write(tx, 'Q', b'q7')
        store.write(tx, 'R', b'r7')
        store.commit(tx)  # revision 7, two keys
        replica.step(store, limit=1)
        print('rev 7 page 1, still seeing:',
              replica.read(['Q', 'R']))
        replica.step(store, limit=1)
        print('rev 7 page 2, now seeing  :',
              replica.read(['Q', 'R']))
        print('caught up                 :', replica.step(store))

        replica.close()
        replica = Replica(replica_path)
        print('after reopen              :',
              replica.read(['A', 'AA', 'B', 'C', 'Z', 'Q', 'R']))
        print('incremental catch-up      :', replica.step(store))

        # Large-snapshot memory budget: 384 x 16 KiB, pages of 4.
        big_master = Path(temp) / 'big-master.db'
        big_replica = Path(temp) / 'big-replica.db'
        big_store = Store(big_master)
        payload = b'k' * (16 * 1024)
        for batch_index in range(12):
            tx = big_store.begin()
            for row in range(32):
                index = batch_index * 32 + row
                big_store.write(tx, 'key-%03d' % index,
                                payload + index.to_bytes(2, 'big'))
            big_store.commit(tx)
        big_replica = Replica(big_replica)
        tracemalloc.start()
        while big_replica.step(big_store, limit=4) != 'published':
            pass
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print('large rebuild python peak : %.1f KiB (limit 4096 KiB)'
              % (peak / 1024))
        print('last page values          :',
              big_replica.read(['key-380', 'key-383']))
        snapshot = big_store.open_snapshot()
        print('snapshot slot reusable    : revision', snapshot.revision)
        snapshot.close()
        big_replica.close()
        replica.close()


if __name__ == '__main__':
    main()
