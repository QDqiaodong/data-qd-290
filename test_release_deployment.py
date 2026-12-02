"""Acceptance tests for the offline multi-channel release delivery path.

Covers the master-side ``capture_release`` / ``release_manifest`` /
``read_release_page`` / ``drop_release`` export and the isolated
``DeploymentTarget`` install state machine, including the three acceptance
walkthroughs from the task brief (scenario 3's memory budget lives in
``test_release_memory.py``).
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

from transactions import (
    AssetRejected, DeploymentRejected, DeploymentTarget, Store,
)

PROJECT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# Fixture helpers
# ----------------------------------------------------------------------
def asset(rank, deps=(), body=b'body'):
    """Build a valid ``(key, value)`` pair with matching SHA-256 digest."""
    header = ','.join(deps).encode('ascii')
    value = header + b'\n' + body
    return 'asset/%d/%s' % (rank, hashlib.sha256(value).hexdigest()), value


def key_of(pair):
    return pair[0]


def upload_all(store, pairs, *, batch=32):
    """Upload pairs in batches small enough for the 256 KiB batch cap."""
    items = list(pairs)
    for start in range(0, len(items), batch):
        store.put_assets(dict(items[start:start + batch]))


def page_all(store, name, *, limit=4):
    """Return ``(keys, bytes_by_key, total_bytes)`` while paging one release."""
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


# ----------------------------------------------------------------------
# Master-side export validation
# ----------------------------------------------------------------------
class CaptureValidationTests(unittest.TestCase):
    def test_export_entrypoints_require_managed_assets(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'plain.db')
            with self.assertRaises(ValueError):
                store.capture_release('r1', ['blue'])
            with self.assertRaises(ValueError):
                store.release_manifest('r1')
            with self.assertRaises(ValueError):
                store.read_release_page('r1')
            with self.assertRaises(ValueError):
                store.drop_release('r1')

    def test_name_and_channels_must_follow_channel_format(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'm.db', managed_assets=True)
            for bad_name in ('Blue', '1blue', '-blue', 'b' * 33, '', 'a/b'):
                with self.assertRaises(ValueError):
                    store.capture_release(bad_name, ['blue'])
            for bad_channels in (
                    'blue',
                    ['Blue'], ['1blue'], ['b' * 33],
                    [], ['blue', 'blue'],
                    ['c%02d' % i for i in range(17)]):
                with self.assertRaises(ValueError):
                    store.capture_release('r1', bad_channels)
            # A tuple of names is accepted.
            leaf, leaf_v = asset(0, body=b'leaf')
            store.put_assets({leaf: leaf_v})
            tx = store.begin()
            store.write(tx, 'live/blue', leaf.encode())
            store.commit(tx)
            manifest = store.capture_release('r1', ('blue',))
            self.assertEqual(manifest['channels'], {'blue': leaf})

    def test_manifest_shape_and_caller_mutation_independence(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'm.db', managed_assets=True)
            leaf, leaf_v = asset(0, body=b'leaf')
            mid, mid_v = asset(1, [leaf], b'mid')
            root, root_v = asset(2, [mid], b'root')
            store.put_assets({leaf: leaf_v, mid: mid_v, root: root_v})
            tx = store.begin()
            store.write(tx, 'live/blue', root.encode())
            store.write(tx, 'live/green', b'')
            store.commit(tx)
            manifest = store.capture_release('pkg', ['blue', 'green'])
            self.assertEqual(set(manifest), {'revision', 'channels', 'assets'})
            self.assertIsInstance(manifest['revision'], int)
            self.assertEqual(manifest['channels'],
                             {'blue': root, 'green': None})
            self.assertEqual(manifest['assets'],
                             tuple(sorted(((leaf, len(leaf_v)),
                                          (mid, len(mid_v)),
                                          (root, len(root_v))))))
            # The returned dictionary is the caller's own.
            manifest['channels']['blue'] = 'mutated'
            manifest['assets'] = ()
            again = store.release_manifest('pkg')
            self.assertEqual(again['channels']['blue'], root)
            self.assertEqual(len(again['assets']), 3)
            fresh = store.release_manifest('pkg')
            fresh['channels']['green'] = 'x'
            self.assertIsNone(store.release_manifest('pkg')['channels']['green'])

    def test_duplicate_name_value_error_and_two_package_capacity(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'm.db', managed_assets=True)
            leaf, leaf_v = asset(0, body=b'leaf')
            store.put_assets({leaf: leaf_v})
            tx = store.begin()
            store.write(tx, 'live/blue', leaf.encode())
            store.commit(tx)
            store.capture_release('one', ['blue'])
            store.capture_release('two', ['blue'])
            with self.assertRaises(ValueError):
                store.capture_release('one', ['blue'])
            with self.assertRaises(DeploymentRejected) as caught:
                store.capture_release('three', ['blue'])
            self.assertEqual(caught.exception.reason, 'capacity')
            # The rejected third package left no half package.
            self.assertEqual(
                [store.release_manifest(n)['channels'] for n in ('one', 'two')],
                [{'blue': leaf}, {'blue': leaf}])
            for name in ('one', 'two', 'three'):
                if name == 'three':
                    with self.assertRaises(KeyError):
                        store.release_manifest(name)
                else:
                    self.assertEqual(store.release_manifest(name)['channels'],
                                     {'blue': leaf})
            # Dropping one frees a slot; the duplicate name is still refused.
            store.drop_release('one')
            store.capture_release('three', ['blue'])
            with self.assertRaises(ValueError):
                store.capture_release('three', ['blue'])

    def test_unknown_valid_name_is_keyerror_everywhere(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'm.db', managed_assets=True)
            for call in (lambda: store.release_manifest('ghost'),
                         lambda: store.read_release_page('ghost'),
                         lambda: store.drop_release('ghost')):
                with self.assertRaises(KeyError):
                    call()

    def test_page_rules_repeatability_and_reopen_resume(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'm.db'
            store = Store(path, managed_assets=True)
            # A rank-increasing chain of five assets reaches every pair from
            # the single channel root.
            pairs = []
            for rank in range(5):
                deps = [key_of(pairs[-1])] if pairs else ()
                pairs.append(asset(rank, deps,
                                   body=('body-%02d' % rank).encode()))
            upload_all(store, pairs)
            root_key, _root_v = pairs[-1]
            tx = store.begin()
            store.write(tx, 'live/blue', root_key.encode())
            store.commit(tx)
            store.capture_release('p', ['blue'])
            self.assertEqual(
                len(store.release_manifest('p')['assets']), 5)
            with self.assertRaises(ValueError):
                store.read_release_page('p', offset=-1)
            with self.assertRaises(ValueError):
                store.read_release_page('p', limit=0)
            with self.assertRaises(ValueError):
                store.read_release_page('p', limit=33)
            with self.assertRaises(ValueError):
                store.read_release_page('p', offset=2, limit=1.5)
            only, done = store.read_release_page('p', offset=5)
            self.assertEqual(only, ())
            self.assertTrue(done)
            page0a, done0 = store.read_release_page('p', offset=0, limit=2)
            page0b, _ = store.read_release_page('p', offset=0, limit=2)
            self.assertEqual(page0a, page0b)
            self.assertFalse(done0)
            # A new Store handle resumes from an arbitrary legal offset.
            reopened = Store(path)
            rest = []
            offset = len(page0a)
            while True:
                rows, done = reopened.read_release_page(
                    'p', offset=offset, limit=2)
                rest.extend(rows)
                offset += len(rows)
                if done:
                    break
            ordered_keys = [key for key, _size in
                            store.release_manifest('p')['assets']]
            self.assertEqual([k for k, _ in page0a + tuple(rest)],
                             ordered_keys)
            all_bytes = dict(page0a + tuple(rest))
            for key, value in pairs:
                self.assertEqual(all_bytes[key], value)

    def test_capture_missing_dependency_leaves_no_package(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'm.db'
            store = Store(path, managed_assets=True)
            deep, deep_v = asset(0, body=b'deep')
            mid, mid_v = asset(1, [deep], b'mid')
            root, root_v = asset(2, [mid], b'root')
            store.put_assets({deep: deep_v, mid: mid_v, root: root_v})
            tx = store.begin()
            store.write(tx, 'live/blue', root.encode())
            store.commit(tx)
            # Simulate source catalog damage / a dependency actually gone.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('DELETE FROM assets WHERE key=?', (deep,))
            with self.assertRaises(AssetRejected) as caught:
                store.capture_release('bad', ['blue'])
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertEqual(caught.exception.key, deep)
            with self.assertRaises(KeyError):
                store.release_manifest('bad')
            with self.assertRaises(KeyError):
                store.read_release_page('bad')
            with self.assertRaises(KeyError):
                store.drop_release('bad')
            # The failed capture did not consume the two-package budget;
            # re-uploading the missing asset makes capture succeed.
            store.put_assets({deep: deep_v})
            manifest = store.capture_release('good', ['blue'])
            self.assertEqual(manifest['channels']['blue'], root)


class DeploymentTargetConstructorTests(unittest.TestCase):
    def test_capacity_rules_and_persistence(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 't.db'
            with self.assertRaises(ValueError):
                DeploymentTarget(path)
            for bad in (0, -1, 32 * 1024 * 1024 + 1, 1.5, True, '1024'):
                with self.assertRaises(ValueError):
                    DeploymentTarget(Path(temp) / ('bad-%r' % (bad,)).replace(
                        '/', '_'), capacity_bytes=bad)
            target = DeploymentTarget(path, capacity_bytes=1)
            self.assertEqual(target._capacity, 1)
            # Reopen with omitted or identical quota.
            self.assertEqual(DeploymentTarget(path)._capacity, 1)
            self.assertEqual(
                DeploymentTarget(path, capacity_bytes=1)._capacity, 1)
            with self.assertRaises(ValueError):
                DeploymentTarget(path, capacity_bytes=2)
            big = Path(temp) / 'big.db'
            DeploymentTarget(big, capacity_bytes=32 * 1024 * 1024)
            self.assertEqual(
                DeploymentTarget(big)._capacity, 32 * 1024 * 1024)

    def test_read_release_before_first_install_is_none(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=1024)
            self.assertIsNone(target.read_release(['blue']))
            with self.assertRaises(ValueError):
                target.read_release('blue')
            with self.assertRaises(ValueError):
                target.read_release([])
            with self.assertRaises(ValueError):
                target.read_release(['blue', 'blue'])


class ManifestValidationTests(unittest.TestCase):
    def _target(self, temp):
        return DeploymentTarget(Path(temp) / 't.db', capacity_bytes=64 * 1024)

    def _good_manifest(self):
        key, value = asset(0, body=b'x')
        return {
            'revision': 7,
            'channels': {'blue': key},
            'assets': [(key, len(value))],
        }, key, value

    def test_structurally_bad_manifests_are_invalid_manifest(self):
        with TemporaryDirectory() as temp:
            target = self._target(temp)
            good, key, _value = self._good_manifest()
            bad_manifests = [
                None, 'manifest', [], 42,
                {**good, 'revision': -1},
                {**good, 'revision': 1.0},
                {**good, 'revision': True},
                {**good, 'channels': []},
                {**good, 'channels': {}},
                {**good, 'channels': {'Blue': key}},
                {**good, 'channels': {'blue': 'not-a-key'}},
                {**good, 'assets': []},  # channels root missing from assets
                {**good, 'assets': 'nope'},
                {**good, 'assets': [(key, 0)]},
                {**good, 'assets': [(key, 65537)]},
                {**good, 'assets': [(key, 1.5)]},
                {**good, 'assets': [(key, True)]},
                {**good, 'assets': [('asset/8/' + '0' * 64, 10)]},
                {**good, 'assets': [(key, 10), (key, 10)]},
                {**good, 'assets': [('asset/0/' + 'f' * 64, 10),
                                    ('asset/0/' + '0' * 64, 10)]},
            ]
            for bad in bad_manifests:
                with self.subTest(bad=bad):
                    with self.assertRaises(DeploymentRejected) as caught:
                        target.begin_release(bad)
                    self.assertEqual(caught.exception.reason,
                                     'invalid_manifest')
                    self.assertIsNone(caught.exception.required)

    def test_busy_same_manifest_idempotent_and_cancel_frees_slot(self):
        with TemporaryDirectory() as temp:
            target = self._target(temp)
            manifest, key, value = self._good_manifest()
            missing = target.begin_release(manifest)
            self.assertEqual(missing, (key,))
            # Same content, different dict/container shapes: still the missing
            # keys (now empty after staging).
            target.stage_release([(key, value)])
            self.assertEqual(target.begin_release(
                {'revision': 7, 'channels': dict(manifest['channels']),
                 'assets': list(manifest['assets'])}), ())
            other = {
                'revision': 8,
                'channels': {'blue': None},
                'assets': (),
            }
            with self.assertRaises(DeploymentRejected) as caught:
                target.begin_release(other)
            self.assertEqual(caught.exception.reason, 'busy')
            target.cancel_release()
            # Cancel is repeatable.
            target.cancel_release()
            # The staged exclusive bytes were removed with the package.
            with closing(sqlite3.connect(target.path)) as db:
                self.assertEqual(
                    db.execute('SELECT COUNT(*) FROM t_assets').fetchone()[0],
                    0)
            # A different manifest can now be prepared.
            self.assertEqual(target.begin_release(other), ())
            target.cancel_release()


class StageValidationTests(unittest.TestCase):
    def test_stage_requires_pending_and_container_rules(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=1024 * 1024)
            key, value = asset(0, body=b'x')
            manifest = {'revision': 1, 'channels': {'blue': key},
                        'assets': [(key, len(value))]}
            with self.assertRaises(ValueError):
                target.stage_release([(key, value)])
            target.begin_release(manifest)
            with self.assertRaises(ValueError):
                target.stage_release('rows')
            with self.assertRaises(ValueError):
                target.stage_release([])
            with self.assertRaises(ValueError):
                target.stage_release([(key, value)] * 33)
            with self.assertRaises(ValueError):
                target.stage_release([('not-a-pair')])
            with self.assertRaises(ValueError):
                target.stage_release([(123, value)])
            with self.assertRaises(ValueError):
                target.stage_release([(key, 'not-bytes')])

    def test_invalid_rows_reject_whole_batch_and_name_the_key(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=1024 * 1024)
            good_key, good_value = asset(0, body=b'good')
            other_key, other_value = asset(0, body=b'other')
            manifest = {'revision': 1, 'channels': {'blue': good_key},
                        'assets': [(good_key, len(good_value))]}
            target.begin_release(manifest)
            # Key not listed.
            with self.assertRaises(DeploymentRejected) as c1:
                target.stage_release([(other_key, other_value)])
            self.assertEqual(c1.exception.reason, 'invalid_asset')
            self.assertEqual(c1.exception.key, other_key)
            # Length mismatch.
            with self.assertRaises(DeploymentRejected) as c2:
                target.stage_release([(good_key, good_value + b'x')])
            self.assertEqual(c2.exception.key, good_key)
            # SHA-256 mismatch (key digest names the original value).
            with self.assertRaises(DeploymentRejected) as c3:
                target.stage_release([(good_key, b'tampered-bytes')])
            self.assertEqual(c3.exception.reason, 'invalid_asset')
            # Bad dependency header/rank.
            bad_dep_key = 'asset/0/' + 'a' * 64
            bad_value = (bad_dep_key.encode() + b'\nbody')
            bad_key = 'asset/1/' + hashlib.sha256(bad_value).hexdigest()
            with self.assertRaises(DeploymentRejected) as c4:
                target.stage_release([(good_key, good_value),
                                      (bad_key, bad_value)])
            self.assertEqual(c4.exception.key, bad_key)
            # The valid row in the rejected batch was not received either.
            self.assertEqual(target.begin_release(dict(manifest)),
                             (good_key,))
            # A clean batch (with a repeated duplicate) lands once.
            target.stage_release([(good_key, good_value),
                                  (good_key, good_value)])
            self.assertEqual(target.begin_release(dict(manifest)), ())

    def test_batch_total_cap_is_value_error_and_batch_is_atomic(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=32 * 1024 * 1024)
            pairs = [asset(0, body=bytes([0x40 + i]) * (65536 - 1))
                     for i in range(5)]
            assets = sorted((key, len(value)) for key, value in pairs)
            manifest = {'revision': 1,
                        'channels': {'blue': pairs[0][0]},
                        'assets': assets}
            target.begin_release(manifest)
            with self.assertRaises(ValueError):
                target.stage_release(pairs)  # 5 * 64 KiB > 256 KiB
            with closing(sqlite3.connect(target.path)) as db:
                self.assertEqual(
                    db.execute('SELECT COUNT(*) FROM t_assets').fetchone()[0],
                    0)


class CapacityBillingTests(unittest.TestCase):
    def test_union_billing_required_and_no_pending_on_reject(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 't.db'
            # Active config holds one 100-byte leaf.
            active_key, active_value = asset(0, body=b'a' * 99)  # 100 B value
            target = DeploymentTarget(path, capacity_bytes=1000)
            active_manifest = {
                'revision': 1, 'channels': {'blue': active_key},
                'assets': [(active_key, len(active_value))]}
            target.begin_release(active_manifest)
            target.stage_release([(active_key, active_value)])
            self.assertEqual(target.activate_release(), 1)
            active_total = len(active_value)

            # Candidate shares the active key and adds one 200-byte root whose
            # dependency is the active leaf.
            new_root, new_root_value = asset(1, [active_key],
                                             body=b'r' * 128)
            candidate = {
                'revision': 2,
                'channels': {'blue': new_root},
                'assets': [(active_key, active_total),
                           (new_root, len(new_root_value))]}
            required = active_total + len(new_root_value)
            # The union footprint is strictly larger than the active-only quota.
            self.assertGreater(required, active_total)
            target_small = DeploymentTarget(Path(temp) / 'small.db',
                                            capacity_bytes=active_total)
            target_small.begin_release(active_manifest)
            target_small.stage_release([(active_key, active_value)])
            target_small.activate_release()
            with self.assertRaises(DeploymentRejected) as caught:
                target_small.begin_release(candidate)
            self.assertEqual(caught.exception.reason, 'capacity')
            self.assertEqual(caught.exception.required, required)
            # No pending package was created: a same-size active manifest can
            # be prepared (idempotent) and the active config stays readable.
            self.assertEqual(target_small.begin_release(active_manifest), ())
            view = target_small.read_release(['blue'])
            self.assertEqual(view[0], 1)
            self.assertEqual(view[1]['blue'], active_key)
            self.assertEqual(dict(view[2])[active_key], active_value)

            # The generously-quota'd target admits the candidate and reports
            # only the genuinely new root as missing.
            self.assertEqual(target.begin_release(candidate), (new_root,))

    def test_same_key_different_declared_length_is_invalid_manifest(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=1024 * 1024)
            key, value = asset(0, body=b'active')
            manifest = {'revision': 1, 'channels': {'blue': key},
                        'assets': [(key, len(value))]}
            target.begin_release(manifest)
            target.stage_release([(key, value)])
            target.activate_release()
            tampered = {'revision': 2, 'channels': {'blue': key},
                        'assets': [(key, len(value) + 1)]}
            with self.assertRaises(DeploymentRejected) as caught:
                target.begin_release(tampered)
            self.assertEqual(caught.exception.reason, 'invalid_manifest')
            self.assertEqual(caught.exception.key, key)


class ActivationClosureTests(unittest.TestCase):
    def _installed(self, temp):
        target = DeploymentTarget(Path(temp) / 't.db',
                                  capacity_bytes=4 * 1024 * 1024)
        leaf, lv = asset(0, body=b'leaf')
        mid, mv = asset(1, [leaf], b'mid')
        root, rv = asset(2, [mid], b'root')
        manifest = {'revision': 3, 'channels': {'blue': root},
                    'assets': [(leaf, len(lv)), (mid, len(mv)),
                               (root, len(rv))]}
        target.begin_release(manifest)
        target.stage_release([(leaf, lv), (mid, mv), (root, rv)])
        self.assertEqual(target.activate_release(), 3)
        return target, (leaf, lv), (mid, mv), (root, rv)

    def test_missing_bytes_named_and_active_unchanged_then_retry(self):
        with TemporaryDirectory() as temp:
            target = DeploymentTarget(Path(temp) / 't.db',
                                      capacity_bytes=4 * 1024 * 1024)
            leaf, lv = asset(0, body=b'leaf')
            mid, mv = asset(1, [leaf], b'mid')
            root, rv = asset(2, [mid], b'root')
            manifest = {'revision': 9, 'channels': {'blue': root},
                        'assets': [(leaf, len(lv)), (mid, len(mv)),
                                   (root, len(rv))]}
            target.begin_release(manifest)
            target.stage_release([(leaf, lv), (mid, mv)])  # root missing
            with self.assertRaises(DeploymentRejected) as caught:
                target.activate_release()
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertEqual(caught.exception.key, root)
            self.assertIsNone(target.read_release(['blue']))
            # Complete the bytes and activate on retry.
            target.stage_release([(root, rv)])
            self.assertEqual(target.activate_release(), 9)
            revision, selections, rows = target.read_release(['blue'])
            self.assertEqual(revision, 9)
            self.assertEqual(selections, {'blue': root})
            self.assertEqual(dict(rows)[root], rv)

    def test_unlisted_deep_dependency_uses_active_bytes_but_still_rejects(self):
        with TemporaryDirectory() as temp:
            target, (leaf, lv), (mid, mv), (root, rv) = self._installed(temp)
            # A new package whose manifest drops the deep leaf from assets.
            broken = {'revision': 4, 'channels': {'blue': root},
                      'assets': [(mid, len(mv)), (root, len(rv))]}
            target.begin_release(broken)
            # The listed rows are already present from the active install;
            # re-staging them is accepted.
            target.stage_release([(mid, mv), (root, rv)])
            with self.assertRaises(DeploymentRejected) as caught:
                target.activate_release()
            self.assertEqual(caught.exception.reason, 'invalid_manifest')
            self.assertEqual(caught.exception.key, leaf)
            # Active config is the original package, byte-for-byte.
            revision, selections, rows = target.read_release(['blue'])
            self.assertEqual((revision, selections), (3, {'blue': root}))
            self.assertEqual(dict(rows)[leaf], lv)
            self.assertEqual(len(rows), 3)
            target.cancel_release()
            self.assertEqual(target.read_release(['blue'])[0], 3)

    def test_extra_unrelated_listed_asset_rejected(self):
        with TemporaryDirectory() as temp:
            target, _l, _m, _r = self._installed(temp)
            extra, extra_v = asset(0, body=b'unrelated-extra')
            leaf_k, leaf_v = asset(0, body=b'leaf-two')
            mid_k, mid_v = asset(1, [leaf_k], b'mid-two')
            root_k, root_v = asset(2, [mid_k], b'root-two')
            entries = sorted([(leaf_k, len(leaf_v)), (mid_k, len(mid_v)),
                             (root_k, len(root_v)), (extra, len(extra_v))])
            manifest = {'revision': 5, 'channels': {'blue': root_k},
                        'assets': entries}
            target.begin_release(manifest)
            target.stage_release([(leaf_k, leaf_v), (mid_k, mid_v),
                                  (root_k, root_v), (extra, extra_v)])
            with self.assertRaises(DeploymentRejected) as caught:
                target.activate_release()
            self.assertEqual(caught.exception.reason, 'invalid_manifest')
            self.assertEqual(caught.exception.key, extra)
            # Old active package still served.
            self.assertEqual(target.read_release(['blue'])[0], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
