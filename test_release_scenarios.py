"""Acceptance walkthroughs 1 and 2 for offline release delivery.

These exercise the full operator path described in the task brief:
capacity-boundary selection with online sweep durability, cross-process
staging, a real SQLite write-lock failure and offline activation.
"""
import hashlib
import sqlite3
import subprocess
import sys
import threading
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import DeploymentRejected, DeploymentTarget, Store

PROJECT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# Self-contained fixtures and helpers
# ----------------------------------------------------------------------
def asset(rank, deps=(), body=b'body'):
    """Build a valid ``(key, value)`` pair with matching SHA-256 digest."""
    header = ','.join(deps).encode('ascii')
    value = header + b'\n' + body
    return 'asset/%d/%s' % (rank, hashlib.sha256(value).hexdigest()), value


def upload_all(store, pairs, *, batch=32):
    """Upload pairs in batches small enough for the 256 KiB batch cap."""
    items = list(pairs)
    for start in range(0, len(items), batch):
        store.put_assets(dict(items[start:start + batch]))


def page_all(store, name, *, limit=4):
    """Return ``(keys, bytes_by_key, total_bytes)`` while paging a release."""
    keys = []
    data = {}
    total = 0
    offset = 0
    while True:
        rows, done = store.read_release_page(name, offset=offset, limit=limit)
        for key, value in rows:
            keys.append(key)
            data[key] = value
            total += len(value)
        offset += len(rows)
        if done:
            return tuple(keys), data, total


def ferry(store, name, target, *, limit=4, stage_pages=True):
    """Run the operator ferry loop for one captured package."""
    manifest = store.release_manifest(name)
    missing = target.begin_release(manifest)
    transferred = 0
    offset = 0
    while True:
        rows, done = store.read_release_page(name, offset=offset, limit=limit)
        if rows and stage_pages:
            target.stage_release(rows)
            transferred += sum(len(value) for _key, value in rows)
        offset += len(rows)
        if done:
            break
    return manifest, missing, transferred


CHILD_STAGE = r'''
import sys
sys.path.insert(0, sys.argv[1])
from transactions import DeploymentTarget
path = sys.argv[2]
rows = []
i = 3
while i + 1 < len(sys.argv):
    rows.append((sys.argv[i], bytes.fromhex(sys.argv[i + 1])))
    i += 2
DeploymentTarget(path).stage_release(rows)
print("staged %d rows" % len(rows))
'''


def stage_in_subprocess(target_path, rows):
    """Simulate an independent process finishing the missing bytes."""
    argv = [sys.executable, '-I', '-c', CHILD_STAGE,
            str(PROJECT_DIR), str(target_path)]
    for key, value in rows:
        argv.extend([key, value.hex()])
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise AssertionError('staging child failed: %s\n%s'
                             % (result.stdout, result.stderr))
    return result.stdout.strip()


class WriteLockHolder(threading.Thread):
    """Hold a real SQLite RESERVED write lock until released."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = str(path)
        self.ready = threading.Event()
        self.release = threading.Event()
        self.error = None
        self.conn = None

    def run(self):
        try:
            self.conn = sqlite3.connect(self.path, timeout=0)
            self.conn.execute('BEGIN IMMEDIATE')
            self.ready.set()
            self.release.wait(15)
            self.conn.rollback()
            self.conn.close()
        except BaseException as exc:  # pragma: no cover - reported via test
            self.error = exc
            self.ready.set()

    def stop(self):
        self.release.set()
        self.join(10)


class AcceptanceScenarioOneTests(unittest.TestCase):
    def test_capacity_boundary_pinned_pages_sweep_and_drop_reclaim(self):
        with TemporaryDirectory() as temp:
            root_dir = Path(temp)
            master_path = root_dir / 'master.db'
            target_path = root_dir / 'target.db'

            # --- Build the fixture world on the master. -------------------
            # P1 (first delivered package): blue=old_root over a shared layer.
            la = asset(0, body=b'A' * 200)
            lb = asset(0, body=b'B' * 200)
            old_mid = asset(1, [la[0], lb[0]], b'M' * 120)
            old_root = asset(2, [old_mid[0]], b'R' * 80)
            g_leaf = asset(0, body=b'G-leaf-body')
            g_root = asset(1, [g_leaf[0]], b'G-root-body')
            # Candidate A (installable): a new equal-shape root reusing the
            # P1 multi-layer dependency already present on the target.
            a_root = asset(2, [old_mid[0]], b'a' * 80)
            # Candidate B: a disjoint mirror with equal per-node byte lengths
            # (equal-bytes, different-key multi-layer dependency).
            b_la = asset(0, body=b'C' * 200)
            b_lb = asset(0, body=b'D' * 200)
            b_mid = asset(1, [b_la[0], b_lb[0]], b'N' * 120)
            b_root = asset(2, [b_mid[0]], b'b' * 80)
            # The final master switch after the first page of C-a.
            n_leaf = asset(0, body=b'final-leaf')
            n_mid = asset(1, [n_leaf[0]], b'final-mid')
            n_root = asset(2, [n_mid[0]], b'final-root')
            # Completely unrelated idle assets.
            idle_x = asset(0, body=b'idle-x-unused')
            idle_y = asset(0, body=b'idle-y-unused')

            all_pairs = [la, lb, old_mid, old_root, g_leaf, g_root,
                         a_root, b_la, b_lb, b_mid, b_root,
                         n_leaf, n_mid, n_root, idle_x, idle_y]
            store = Store(master_path, managed_assets=True,
                          retained_commits=2)
            upload_all(store, all_pairs)
            tx = store.begin()
            store.write(tx, 'live/blue', old_root[0].encode())
            store.write(tx, 'live/green', g_root[0].encode())
            store.commit(tx)
            print('\n[scenario1] initial master revision:', store._revision)

            m1 = store.capture_release('p1', ['blue', 'green'])
            self.assertEqual(m1['revision'], store._revision)

            # The two candidate packages carry equal total bytes.
            size_a = (len(a_root[1]) + len(old_mid[1]) + len(la[1])
                      + len(lb[1]) + len(g_leaf[1]) + len(g_root[1]))
            size_b = (len(b_root[1]) + len(b_mid[1]) + len(b_la[1])
                      + len(b_lb[1]) + len(g_leaf[1]) + len(g_root[1]))
            self.assertEqual(size_a, size_b)

            # Boundary quota: exactly active P1 + candidate A's single new
            # root; candidate B adds a whole fresh mirror layer.
            active_total = sum(len(pair[1])
                              for pair in (old_root, old_mid, la, lb,
                                           g_leaf, g_root))
            req_a = active_total + len(a_root[1])
            req_b = (active_total + len(b_root[1]) + len(b_mid[1])
                     + len(b_la[1]) + len(b_lb[1]))
            capacity = req_a
            self.assertLess(capacity, 32 * 1024 * 1024)
            print('[scenario1] active bytes=%d required(A)=%d '
                  'required(B)=%d quota=%d'
                  % (active_total, req_a, req_b, capacity))

            # --- Install P1 on the target at the boundary quota. -----------
            target = DeploymentTarget(target_path, capacity_bytes=capacity)
            m1_back, _missing, _sent1 = ferry(store, 'p1', target, limit=4)
            self.assertEqual(m1_back, m1)
            rev1 = target.activate_release()
            self.assertEqual(rev1, m1['revision'])
            view = target.read_release(['blue', 'green'])
            self.assertEqual(view[0], rev1)
            self.assertEqual(view[1],
                             {'blue': old_root[0], 'green': g_root[0]})
            self.assertEqual(dict(view[2])[old_root[0]], old_root[1])
            print('[scenario1] target after P1 install rev=%d blue=%s '
                  'green=%s' % (rev1, view[1]['blue'][:24],
                                 view[1]['green'][:24]))

            # Free one of the two master package slots after the transfer.
            store.drop_release('p1')

            # --- Capture the two candidates (master blue moves twice). ------
            tx = store.begin()
            store.write(tx, 'live/blue', a_root[0].encode())
            store.commit(tx)
            mA = store.capture_release('c-a', ['blue', 'green'])
            tx = store.begin()
            store.write(tx, 'live/blue', b_root[0].encode())
            store.commit(tx)
            mB = store.capture_release('c-b', ['blue', 'green'])
            self.assertEqual(len(mA['assets']), 6)
            self.assertEqual(len(mB['assets']), 6)

            # --- The expensive candidate is blocked with a real required. ---
            with self.assertRaises(DeploymentRejected) as caught:
                target.begin_release(mB)
            self.assertEqual(caught.exception.reason, 'capacity')
            self.assertEqual(caught.exception.required, req_b)
            print('[scenario1] capacity rejection required=%d (quota=%d)'
                  % (caught.exception.required, capacity))
            # The rejection occupied no install slot: A is admitted and only
            # its new root is missing on the target.
            missing_a = target.begin_release(mA)
            self.assertEqual(missing_a, (a_root[0],))
            view = target.read_release(['blue', 'green'])
            self.assertEqual(view[0], rev1)
            self.assertEqual(view[1]['blue'], old_root[0])

            # --- Read one page of the installable package before churn. ----
            first_page, first_done = store.read_release_page(
                'c-a', offset=0, limit=4)
            self.assertEqual(len(first_page), 4)
            self.assertFalse(first_done)
            target.stage_release(first_page)  # shared bytes, idempotent

            # --- Master moves blue to the final graph and ages the log. -----
            tx = store.begin()
            store.write(tx, 'live/blue', n_root[0].encode())
            store.commit(tx)
            for i in range(6):
                tx = store.begin()
                store.write(tx, 'cfg/tick-%02d' % i,
                            ('v%d' % i).encode())
                store.commit(tx)
            print('[scenario1] master revision after switch+churn:',
                  store._revision, '| retained commits:', store._retained)

            # --- Full sweep round, limit=1 steps, package still alive. -----
            store.begin_asset_sweep()
            removed_round1 = []
            while True:
                done, removed = store.sweep_assets(limit=1)
                removed_round1.extend(removed)
                if done:
                    break
            print('[scenario1] round1 deleted %d assets: %s'
                  % (len(removed_round1),
                     [k.split('/')[-1][:12] for k in removed_round1]))
            self.assertIn(idle_x[0], removed_round1)
            self.assertIn(old_root[0], removed_round1)
            # Both live packages pin their complete closures.
            for pair in (a_root, old_mid, la, lb, b_root, b_mid, b_la, b_lb,
                         n_root, n_mid, n_leaf, g_root, g_leaf):
                self.assertIsNotNone(store.read_asset(pair[0]), pair[0])

            # --- Reopen the master and finish C-a from any legal page. -----
            reopened = Store(master_path)
            self.assertEqual(reopened.release_manifest('c-a'), mA)
            repeat_page, _ = reopened.read_release_page(
                'c-a', offset=0, limit=4)
            self.assertEqual(repeat_page, first_page)
            got = dict(first_page)
            transferred = sum(len(value) for _key, value in first_page)
            offset = len(first_page)
            while True:
                rows, done = reopened.read_release_page(
                    'c-a', offset=offset, limit=4)
                for key, value in rows:
                    got[key] = value
                    transferred += len(value)
                offset += len(rows)
                if done:
                    break
            ca_expected = dict([a_root, old_mid, la, lb, g_leaf, g_root])
            self.assertEqual(set(got), set(ca_expected))
            for key, size in mA['assets']:
                self.assertEqual(len(got[key]), size)
                self.assertEqual(got[key], ca_expected[key])
            self.assertEqual(transferred,
                             sum(size for _key, size in mA['assets']))
            print('[scenario1] reopened master delivered C-a bytes:',
                  transferred, 'across', len(got), 'assets')

            # The master's current channel entry serves the NEW selection.
            current = reopened.read_channel_assets(
                'blue', expected=n_root[0].encode())
            self.assertEqual(
                tuple(key for key, _value in current),
                tuple(sorted([n_root[0], n_mid[0], n_leaf[0]])))
            self.assertEqual(dict(current)[n_root[0]], n_root[1])
            self.assertEqual(
                dict(reopened.committed())['live/blue'], n_root[0].encode())
            print('[scenario1] master current live/blue ->',
                  n_root[0].split('/')[-1][:16])

            # The target never left the old P1 configuration.
            view = target.read_release(['blue', 'green'])
            self.assertEqual((view[0], view[1]),
                             (rev1, {'blue': old_root[0],
                                     'green': g_root[0]}))

            # --- Drop the finished package; next round reclaims its pins. --
            reopened.drop_release('c-a')
            with self.assertRaises(KeyError):
                reopened.release_manifest('c-a')
            with self.assertRaises(KeyError):
                reopened.read_release_page('c-a')
            with self.assertRaises(KeyError):
                reopened.drop_release('c-a')

            reopened.begin_asset_sweep()
            removed_round2 = []
            while True:
                done, removed = reopened.sweep_assets(limit=1)
                removed_round2.extend(removed)
                if done:
                    break
            print('[scenario1] round2 deleted:',
                  [k.split('/')[-1][:12] for k in removed_round2])
            for pair in (a_root, old_mid, la, lb):
                self.assertIn(pair[0], removed_round2)
                self.assertIsNone(reopened.read_asset(pair[0]), pair[0])
            # C-b (still captured), the final blue graph and green survive.
            for pair in (b_root, b_mid, b_la, b_lb,
                         n_root, n_mid, n_leaf, g_root, g_leaf):
                self.assertIsNotNone(reopened.read_asset(pair[0]), pair[0])
            print('[scenario1] scenario complete')


class AcceptanceScenarioTwoTests(unittest.TestCase):
    def test_omitted_dep_cross_process_fill_lock_and_refresh(self):
        with TemporaryDirectory() as temp:
            root_dir = Path(temp)
            master_path = root_dir / 'master.db'
            target_path = root_dir / 'target.db'
            store = Store(master_path, managed_assets=True,
                          retained_commits=8)

            # --- Fixed old selection P. ------------------------------------
            p_leaf = asset(0, body=b'P-deep-leaf')
            p_mid = asset(1, [p_leaf[0]], b'P-mid')
            p_root = asset(2, [p_mid[0]], b'P-old-root')
            g_leaf = asset(0, body=b'G-leaf-body')
            g_root = asset(1, [g_leaf[0]], b'G-root-body')
            upload_all(store, [p_leaf, p_mid, p_root, g_leaf, g_root])
            tx = store.begin()
            store.write(tx, 'live/blue', p_root[0].encode())
            store.write(tx, 'live/green', g_root[0].encode())
            store.commit(tx)
            mP = store.capture_release('p-old', ['blue', 'green'])
            rev_p = mP['revision']
            print('\n[scenario2] captured old package revision:', rev_p)

            target = DeploymentTarget(target_path,
                                      capacity_bytes=4 * 1024 * 1024)
            ferry(store, 'p-old', target, limit=4)
            self.assertEqual(target.activate_release(), rev_p)
            view = target.read_release(['blue', 'green'])
            self.assertEqual(view[0], rev_p)
            self.assertEqual(view[1],
                             {'blue': p_root[0], 'green': g_root[0]})
            self.assertEqual(dict(view[2])[p_leaf[0]], p_leaf[1])
            print('[scenario2] target before fault: rev=%d blue=%s'
                  % (view[0], view[1]['blue'].split('/')[-1][:16]))

            # --- Manifest deliberately missing one deep dependency. --------
            broken = {
                'revision': mP['revision'],
                'channels': dict(mP['channels']),
                'assets': tuple(item for item in mP['assets']
                                if item[0] != p_leaf[0]),
            }
            target.begin_release(broken)
            listed = {key for key, _size in broken['assets']}
            offset = 0
            while True:
                rows, done = store.read_release_page(
                    'p-old', offset=offset, limit=4)
                wanted = [(key, value) for key, value in rows
                          if key in listed]
                if wanted:
                    target.stage_release(wanted)
                offset += len(rows)
                if done:
                    break
            with self.assertRaises(DeploymentRejected) as caught:
                target.activate_release()
            self.assertEqual(caught.exception.reason, 'invalid_manifest')
            self.assertEqual(caught.exception.key, p_leaf[0])
            print('[scenario2] omitted deep dependency rejected, key=',
                  p_leaf[0].split('/')[-1][:16])
            # Both active channels and values are still the original package.
            view = target.read_release(['blue', 'green'])
            self.assertEqual(view[0], rev_p)
            self.assertEqual(view[1]['blue'], p_root[0])
            self.assertEqual(dict(view[2])[p_leaf[0]], p_leaf[1])
            target.cancel_release()
            target.cancel_release()  # repeatable
            self.assertEqual(target.read_release(['blue', 'green'])[0], rev_p)

            # --- New version Q: brand-new root sharing the deep layer. -----
            q_root = asset(2, [p_mid[0]], bytes([0x51]) * 128)
            store.put_assets({q_root[0]: q_root[1]})
            tx = store.begin()
            store.write(tx, 'live/blue', q_root[0].encode())
            store.commit(tx)
            mQ = store.capture_release('p-new', ['blue', 'green'])
            rev_q = mQ['revision']
            self.assertEqual(rev_q, rev_p + 1)
            missing_q = target.begin_release(mQ)
            self.assertEqual(missing_q, (q_root[0],))
            with self.assertRaises(DeploymentRejected) as caught:
                target.activate_release()
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertEqual(caught.exception.key, q_root[0])
            view = target.read_release(['blue', 'green'])
            self.assertEqual((view[0], view[1]['blue']),
                             (rev_p, p_root[0]))
            print('[scenario2] activation missing new root:',
                  caught.exception.key.split('/')[-1][:16],
                  '| active stays rev', view[0])

            # --- Independent process fills the root, then exits. ----------
            child_out = stage_in_subprocess(target_path,
                                            [(q_root[0], q_root[1])])
            print('[scenario2] independent process:', child_out)
            target2 = DeploymentTarget(target_path)
            view = target2.read_release(['blue', 'green'])
            self.assertEqual((view[0], view[1]['blue']),
                             (rev_p, p_root[0]))
            # Pending Q and its staged bytes survived the process restart.
            self.assertEqual(target2.begin_release(mQ), ())

            # --- A real SQLite write lock makes one activation fail. ------
            holder = WriteLockHolder(target_path)
            holder.start()
            self.assertTrue(holder.ready.wait(5))
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    target2.activate_release()
            finally:
                holder.stop()
            self.assertIsNone(holder.error)
            view = target2.read_release(['blue', 'green'])
            self.assertEqual((view[0], view[1]),
                             (rev_p, {'blue': p_root[0],
                                      'green': g_root[0]}))
            self.assertEqual(target2.begin_release(mQ), ())
            with closing(sqlite3.connect(target_path)) as db:
                self.assertEqual(
                    db.execute('SELECT COUNT(*) FROM pending').fetchone()[0], 1)
                self.assertEqual(
                    db.execute('SELECT length(data) FROM t_assets WHERE key=?',
                               (q_root[0],)).fetchone()[0], len(q_root[1]))
            print('[scenario2] locked activation raised sqlite error; '
                  'active channels and pending artifacts unchanged')

            # --- Lock released: offline activation succeeds. --------------
            installed = target2.activate_release()
            self.assertEqual(installed, rev_q)
            view_q = target2.read_release(['blue', 'green'])
            self.assertEqual(view_q[0], rev_q)
            self.assertEqual(view_q[1],
                             {'blue': q_root[0], 'green': g_root[0]})
            q_rows = dict(view_q[2])
            self.assertEqual(set(q_rows),
                             {q_root[0], p_mid[0], p_leaf[0],
                              g_leaf[0], g_root[0]})
            self.assertEqual(q_rows[q_root[0]], q_root[1])
            self.assertEqual(q_rows[p_leaf[0]], p_leaf[1])
            with closing(sqlite3.connect(target_path)) as db:
                self.assertIsNone(db.execute(
                    'SELECT data FROM t_assets WHERE key=?',
                    (p_root[0],)).fetchone())
                self.assertEqual(
                    db.execute('SELECT COUNT(*) FROM pending').fetchone()[0], 0)
            print('[scenario2] offline activation installed rev', rev_q,
                  '| blue now', q_root[0].split('/')[-1][:16])

            # --- Q2: equal-length brand-new root, same shared deep deps. ---
            # The P package's transfer is finished and Q is installed; drop
            # it to free one of the master's two live package slots.
            store.drop_release('p-old')
            q2_root = asset(2, [p_mid[0]], bytes([0x52]) * 128)
            self.assertEqual(len(q2_root[1]), len(q_root[1]))
            store.put_assets({q2_root[0]: q2_root[1]})
            tx = store.begin()
            store.write(tx, 'live/blue', q2_root[0].encode())
            store.commit(tx)
            mQ2 = store.capture_release('p-new2', ['blue', 'green'])
            target3 = DeploymentTarget(target_path)  # same stored quota
            missing_q2 = target3.begin_release(mQ2)
            self.assertEqual(missing_q2, (q2_root[0],))
            print('[scenario2] Q2 admitted under same quota; missing:',
                  missing_q2[0].split('/')[-1][:16],
                  '| quota', target3._capacity)
            # Reopen the target: the pending Q2 result is identical.
            target4 = DeploymentTarget(target_path)
            self.assertEqual(target4.begin_release(mQ2), (q2_root[0],))
            target4.stage_release([(q2_root[0], q2_root[1])])
            self.assertEqual(target4.activate_release(), mQ2['revision'])
            view_q2 = DeploymentTarget(target_path).read_release(
                ['blue', 'green'])
            self.assertEqual(view_q2[0], mQ2['revision'])
            self.assertEqual(view_q2[1]['blue'], q2_root[0])
            self.assertEqual(dict(view_q2[2])[q2_root[0]], q2_root[1])
            print('[scenario2] reopened target verified Q2 rev',
                  mQ2['revision'], 'complete')


class RollbackTests(unittest.TestCase):
    def test_operator_can_reinstall_a_legal_older_package(self):
        with TemporaryDirectory() as temp:
            root_dir = Path(temp)
            master_path = root_dir / 'master.db'
            target_path = root_dir / 'target.db'
            store = Store(master_path, managed_assets=True)

            old_leaf = asset(0, body=b'old-deep')
            old_mid = asset(1, [old_leaf[0]], b'old-mid')
            old_root = asset(2, [old_mid[0]], b'old-root')
            new_root = asset(2, [old_mid[0]], b'new-root-equal-shape')
            upload_all(store, [old_leaf, old_mid, old_root, new_root])
            tx = store.begin()
            store.write(tx, 'live/blue', old_root[0].encode())
            store.commit(tx)
            m_old = store.capture_release('rel-old', ['blue'])
            target = DeploymentTarget(target_path,
                                      capacity_bytes=4 * 1024 * 1024)
            ferry(store, 'rel-old', target, limit=4)
            self.assertEqual(target.activate_release(), m_old['revision'])
            self.assertEqual(
                target.read_release(['blue'])[1]['blue'], old_root[0])

            # Publish and install the newer root (old exclusive root is freed).
            tx = store.begin()
            store.write(tx, 'live/blue', new_root[0].encode())
            store.commit(tx)
            m_new = store.capture_release('rel-new', ['blue'])
            ferry(store, 'rel-new', target, limit=4)
            self.assertEqual(target.activate_release(), m_new['revision'])
            self.assertEqual(
                target.read_release(['blue'])[1]['blue'], new_root[0])
            with closing(sqlite3.connect(target_path)) as db:
                self.assertIsNone(db.execute(
                    'SELECT 1 FROM t_assets WHERE key=?',
                    (old_root[0],)).fetchone())

            # Roll back to the operator-submitted old package: its root bytes
            # are missing after the newer activation, so begin names it and
            # the ferry re-stages it from the old release pages.
            missing = target.begin_release(m_old)
            self.assertEqual(missing, (old_root[0],))
            _keys, data, _total = page_all(store, 'rel-old', limit=4)
            target.stage_release([(key, value) for key, value in data.items()
                                    if key in {k for k, _s in m_old['assets']}])
            self.assertEqual(target.activate_release(), m_old['revision'])
            view = target.read_release(['blue'])
            self.assertEqual(view[0], m_old['revision'])
            self.assertEqual(view[1]['blue'], old_root[0])
            self.assertEqual(dict(view[2])[old_root[0]], old_root[1])
            # The newer exclusive root was released again.
            with closing(sqlite3.connect(target_path)) as db:
                self.assertIsNone(db.execute(
                    'SELECT 1 FROM t_assets WHERE key=?',
                    (new_root[0],)).fetchone())


if __name__ == '__main__':
    unittest.main(verbosity=2)
