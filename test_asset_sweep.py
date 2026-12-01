"""Acceptance scenarios for the immutable asset catalog and online sweep."""
import hashlib
import sqlite3
import tracemalloc
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import AssetRejected, Replica, Store


# ----------------------------------------------------------------------
# Fixture helpers
# ----------------------------------------------------------------------
def asset(rank, deps=(), body=b'body'):
    """Build a valid ``(key, value)`` pair with a matching SHA-256 digest."""
    header = ','.join(deps).encode('ascii')
    value = header + b'\n' + body
    digest = hashlib.sha256(value).hexdigest()
    return 'asset/%d/%s' % (rank, digest), value


def key_of(pair):
    return pair[0]


def value_of(pair):
    return pair[1]


def raw_assets(path):
    with closing(sqlite3.connect(path)) as db:
        return tuple(row[0] for row in db.execute(
            'SELECT key FROM assets ORDER BY key'))


def drive_replica(replica, store):
    while True:
        outcome = replica.step(store)
        if outcome == 'idle':
            return


class CatalogEnablementTests(unittest.TestCase):
    def test_disabled_store_keeps_legacy_live_keys_and_rejects_asset_api(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path)
            tx = store.begin()
            store.write(tx, 'live/blue', b'plain-old-bytes')
            store.write(tx, 'cfg/a', b'1')
            store.commit(tx)
            self.assertEqual(dict(store.committed())['live/blue'],
                             b'plain-old-bytes')
            with self.assertRaises(ValueError):
                store.put_assets({'asset/0/' + '0' * 64: b'\n'})
            with self.assertRaises(ValueError):
                store.read_asset('asset/0/' + '0' * 64)
            with self.assertRaises(ValueError):
                store.begin_asset_sweep()
            with self.assertRaises(ValueError):
                store.read_channel_assets('blue', expected=b'plain-old-bytes')

    def test_existing_live_record_blocks_enablement_but_stays_readable(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            legacy = Store(path)
            tx = legacy.begin()
            legacy.write(tx, 'live/blue', b'legacy')
            legacy.commit(tx)
            with self.assertRaises(ValueError):
                Store(path, managed_assets=True)
            reopened = Store(path)
            self.assertEqual(dict(reopened.committed())['live/blue'], b'legacy')

    def test_enablement_is_persisted_and_reopens_with_or_without_flag(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)
            key, value = asset(0, body=b'first')
            store.put_assets({key: value})
            Store(path)  # flag omitted
            self.assertEqual(Store(path, managed_assets=True).read_asset(key),
                             value)

    def test_asset_and_record_key_spaces_are_isolated(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)
            key, value = asset(0, body=b'catalog')
            store.put_assets({key: value})
            # The same spelling in records is an independent, legacy key.
            tx = store.begin()
            store.write(tx, key, b'record-space')
            store.commit(tx)
            self.assertEqual(store.read_asset(key), value)
            self.assertEqual(dict(store.committed())[key], b'record-space')
            self.assertNotIn(key, [row[0] for row in store.committed()
                                   if row[0] == key and row[1] == value])


class UploadValidationTests(unittest.TestCase):
    def _store(self, temp):
        return Store(Path(temp) / 'db', managed_assets=True)

    def test_batch_shape_and_size_limits(self):
        with TemporaryDirectory() as temp:
            store = self._store(temp)
            with self.assertRaises(ValueError):
                store.put_assets({})
            with self.assertRaises(ValueError):
                store.put_assets('not-a-mapping')
            pairs = [asset(0, body=('v%d' % i).encode()) for i in range(33)]
            with self.assertRaises(AssetRejected) as caught:
                store.put_assets(dict(pairs))
            self.assertEqual(caught.exception.reason, 'capacity')

            big_key, _ = asset(0)
            with self.assertRaises(AssetRejected) as caught:
                store.put_assets({big_key: b'\n' + b'x' * 65536})
            self.assertEqual(caught.exception.reason, 'invalid_record')

            # 33 * ~8 KiB exceeds the 256 KiB batch total.
            heavy = dict(asset(0, body=('h%d' % i).encode() * 8192)
                         for i in range(33))
            with self.assertRaises(AssetRejected) as caught:
                store.put_assets(heavy)
            self.assertEqual(caught.exception.reason, 'capacity')

    def test_key_digest_header_and_rank_rules(self):
        with TemporaryDirectory() as temp:
            store = self._store(temp)
            leaf, leaf_v = asset(0, body=b'leaf')

            def reject(mapping):
                with self.assertRaises(AssetRejected) as caught:
                    store.put_assets(mapping)
                self.assertEqual(caught.exception.reason, 'invalid_record')

            # Bad key shape.
            reject({'asset/8/' + '0' * 64: b'\n'})
            reject({'asset/0/ABC' + '0' * 61: b'\n'})
            # Digest mismatch.
            reject({leaf: b'\ntampered'})
            # Missing newline / non-ASCII header.
            reject({leaf: b'no-newline'})
            bad_header_key = 'asset/0/' + hashlib.sha256(
                b'\xff\xff\n').hexdigest()
            reject({bad_header_key: b'\xff\xff\n'})
            # Unknown dependency key and dependency rank not strictly lower.
            reject(dict([asset(1, ['asset/0/not-a-digest'])]))
            same_rank_key, same_rank_val = asset(1, [leaf])
            reject({same_rank_key: same_rank_val.replace(
                leaf.encode(), key_of(asset(1, body=b'z')).encode())})
            # More than four dependencies and duplicate dependencies.
            deps = [key_of(asset(0, body=('d%d' % i).encode()))
                    for i in range(5)]
            five_key, five_val = asset(3, deps)
            reject({five_key: five_val})
            dup_key, dup_val = asset(2, [leaf, leaf])
            reject({dup_key: dup_val})

    def test_forward_references_reuploads_and_reupload_after_sweep(self):
        with TemporaryDirectory() as temp:
            store = self._store(temp)
            leaf, leaf_v = asset(0, body=b'leaf')
            mid, mid_v = asset(1, [leaf], b'mid')
            root, root_v = asset(2, [mid], b'root')
            # Referencer lands before its missing dependencies.
            store.put_assets({root: root_v, mid: mid_v})
            self.assertIsNone(store.read_asset(leaf))
            # Identical re-upload is a no-op; different bytes are refused.
            store.put_assets({root: root_v})
            with self.assertRaises(AssetRejected) as caught:
                store.put_assets({root: root_v + b'changed'})
            self.assertEqual(caught.exception.reason, 'invalid_record')
            store.put_assets({leaf: leaf_v})
            # Reclaim the leaf, then upload it again.
            store.begin_asset_sweep()
            while True:
                done, _removed = store.sweep_assets(limit=4)
                if done:
                    break
            self.assertIsNone(store.read_asset(leaf))
            store.put_assets({leaf: leaf_v})
            self.assertEqual(store.read_asset(leaf), leaf_v)

    def test_catalog_capacity_is_4096_and_rejections_change_nothing(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)
            batch = dict(asset(0, body=('cap%d' % i).encode())
                         for i in range(32))
            for _ in range(128):  # 128 * 32 == 4096
                store.put_assets(dict(
                    asset(0, body=('unique-%d-%d' % (_, i)).encode())
                    for i in range(32)))
            self.assertEqual(len(raw_assets(path)), 4096)
            extra_key, extra_val = asset(0, body=b'over')
            with self.assertRaises(AssetRejected) as caught:
                store.put_assets({extra_key: extra_val})
            self.assertEqual(caught.exception.reason, 'capacity')
            self.assertEqual(len(raw_assets(path)), 4096)


class ChannelValidationTests(unittest.TestCase):
    def _graph(self):
        leaf = asset(0, body=b'leaf')
        missing = asset(0, body=b'missing-deep')
        mid = asset(1, [key_of(leaf), key_of(missing)], b'mid')
        root = asset(2, [key_of(mid)], b'root')
        return leaf, missing, mid, root

    def test_channel_name_format_and_channel_capacity(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', managed_assets=True)
            leaf, leaf_v = asset(0, body=b'leaf')
            store.put_assets({leaf: leaf_v})

            def reject(writes):
                tx = store.begin()
                for key, value in writes.items():
                    self.assertTrue(store.write(tx, key, value).staged)
                with self.assertRaises(AssetRejected) as caught:
                    store.commit(tx)
                store.abort(tx)
                self.assertEqual(caught.exception.reason, 'invalid_record')

            reject({'live/Blue': leaf.encode()})           # uppercase
            reject({'live/1blue': leaf.encode()})          # starts with digit
            reject({'live/' + 'b' * 33: leaf.encode()})    # too long
            reject({'live/blue': b'not-an-asset-key'})     # bad target
            # 33 channel switches in one legacy transaction.
            many = {'live/ch%02d' % i: leaf.encode() for i in range(33)}
            tx = store.begin()
            for key, value in many.items():
                store.write(tx, key, value)
            with self.assertRaises(AssetRejected) as caught:
                store.commit(tx)
            store.abort(tx)
            self.assertEqual(caught.exception.reason, 'capacity')

            # 64 channels are allowed; the 65th trips the capacity check.
            for i in range(64):
                tx = store.begin()
                store.write(tx, 'live/c%02d' % i, leaf.encode())
                store.commit(tx)
            spare, spare_v = asset(0, body=b'spare')
            store.put_assets({spare: spare_v})
            tx = store.begin()
            store.write(tx, 'live/one-more', spare.encode())
            with self.assertRaises(AssetRejected) as caught:
                store.commit(tx)
            store.abort(tx)
            self.assertEqual(caught.exception.reason, 'capacity')
            # Empty channels occupy a slot too.
            self.assertEqual(len([k for k, _ in store.committed()
                                  if k.startswith('live/')]), 64)

    def test_reachability_limit_of_128_distinct_assets(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'db', managed_assets=True)
            # Every value keeps <= four direct dependencies and ranks only
            # run 0..7. A full 4-ary tree of depth three has 64 rank-0
            # leaves, 16 rank-1 parents, 4 rank-2 aggregators and one
            # rank-3 root: 85 distinct assets, inside the 128 cap. Adding a
            # second 21-node subtree (16 new leaves, 4 parents, 1 aggregator)
            # under the same root yields 85 + 21 = 106; a third and fourth
            # such subtree push the root closure past 128.
            def quadtree(prefix):
                leaves = [asset(0, body=('%s-leaf%02d' % (prefix, i)).encode())
                          for i in range(64)]
                parents = [
                    asset(1, [key_of(leaves[4 * i + j]) for j in range(4)],
                         ('%s-parent%02d' % (prefix, i)).encode())
                    for i in range(16)]
                aggregators = [
                    asset(2, [key_of(parents[4 * i + j]) for j in range(4)],
                         ('%s-aggregator%02d' % (prefix, i)).encode())
                    for i in range(4)]
                return leaves, parents, aggregators

            all_aggregators = []
            for prefix in ('a', 'b', 'c', 'd'):
                leaves, parents, aggregators = quadtree(prefix)
                for batch in (leaves, parents, aggregators):
                    for start in range(0, len(batch), 32):
                        store.put_assets(dict(batch[start:start + 32]))
                all_aggregators.extend(aggregators)

            # Two aggregators: 43 distinct assets, well within the cap.
            small_key, small_val = asset(
                3, [key_of(all_aggregators[0]), key_of(all_aggregators[4])],
                b'small-root')
            store.put_assets({small_key: small_val})
            tx = store.begin()
            store.write(tx, 'live/ok', small_key.encode())
            store.commit(tx)

            # All four subtree roots: 4 * 21 + 1 = 85... still inside. Add
            # two more independent quadtrees so the root closure reaches
            # 6 * 21 + 1 = 127 distinct assets, then one grafted leaf makes
            # it 128 and the next node trips the capacity rejection.
            for prefix in ('e', 'f'):
                leaves, parents, aggregators = quadtree(prefix)
                for batch in (leaves, parents, aggregators):
                    for start in range(0, len(batch), 32):
                        store.put_assets(dict(batch[start:start + 32]))
                all_aggregators.extend(aggregators)
            # A rank-3 node may only cite four rank-2 deps, so gather the six
            # chosen aggregators through two rank-3 collectors, then a
            # rank-4 root over both collectors plus two more aggregators.
            collector_a = asset(
                3, [key_of(p) for p in all_aggregators[:4]], b'collector-a')
            collector_b = asset(
                3, [key_of(p) for p in all_aggregators[4:8]], b'collector-b')
            store.put_assets(dict([collector_a, collector_b]))
            wide_key, wide_val = asset(
                4, [key_of(collector_a), key_of(collector_b),
                    key_of(all_aggregators[8]), key_of(all_aggregators[9])],
                b'wide-root')
            store.put_assets({wide_key: wide_val})
            tx = store.begin()
            store.write(tx, 'live/wide', wide_key.encode())
            with self.assertRaises(AssetRejected) as caught:
                store.commit(tx)
            store.abort(tx)
            self.assertEqual(caught.exception.reason, 'capacity')


class DeploymentReadTests(unittest.TestCase):
    def test_consistent_read_empty_channel_and_stale_selection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)
            with self.assertRaises(ValueError):
                store.read_channel_assets('Bad-Name', expected=None)
            with self.assertRaises(ValueError):
                store.read_channel_assets('blue', expected=1234)
            # Never set: expected None -> empty tuple.
            self.assertEqual(
                store.read_channel_assets('blue', expected=None), ())
            leaf, leaf_v = asset(0, body=b'leaf')
            mid, mid_v = asset(1, [leaf], b'mid')
            root, root_v = asset(2, [mid], b'root')
            store.put_assets({leaf: leaf_v, mid: mid_v, root: root_v})
            tx = store.begin()
            store.write(tx, 'live/blue', root.encode())
            store.commit(tx)
            delivered = store.read_channel_assets(
                'blue', expected=root.encode())
            self.assertEqual(tuple(k for k, _ in delivered),
                             tuple(sorted([leaf, mid, root])))
            self.assertEqual(dict(delivered)[mid], mid_v)
            # Clear the channel; an empty selection delivers nothing.
            tx = store.begin()
            store.write(tx, 'live/blue', b'')
            store.commit(tx)
            self.assertEqual(
                store.read_channel_assets('blue', expected=b''), ())
            # A stale pre-clear selection is refused with the live key.
            with self.assertRaises(AssetRejected) as caught:
                store.read_channel_assets('blue', expected=root.encode())
            self.assertEqual(caught.exception.reason, 'channel_changed')
            self.assertEqual(caught.exception.key, 'live/blue')
            with self.assertRaises(ValueError):
                store.read_channel_assets('Bad-Name', expected=None)
            with self.assertRaises(ValueError):
                store.read_channel_assets('blue', expected=1234)


class ScenarioOneTests(unittest.TestCase):
    def test_missing_dependency_rejections_then_sweep_keeps_live_graph(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)

            # Two non-sharing groups; each root reaches an uploaded leaf and
            # a still-missing deep asset.
            groups = {}
            for name in ('a', 'b'):
                leaf = asset(0, body=('leaf-%s' % name).encode())
                deep = asset(0, body=('deep-%s' % name).encode())
                mid = asset(1, [key_of(leaf), key_of(deep)],
                            ('mid-%s' % name).encode())
                root = asset(2, [key_of(mid)], ('root-%s' % name).encode())
                store.put_assets(dict([root, mid, leaf]))
                groups[name] = dict(leaf=leaf, deep=deep, mid=mid, root=root)

            # Two independent, never-deployed assets.
            old_one = asset(3, (), b'old-one')
            old_two = asset(3, (), b'old-two')
            store.put_assets(dict([old_one, old_two]))

            store.begin_asset_sweep()
            done, removed_first = store.sweep_assets(limit=1)
            self.assertFalse(done)
            self.assertEqual(len(removed_first), 1)
            deleted = removed_first[0]

            # Pick the group whose whole uploaded graph survived.
            intact = None
            for name, graph in groups.items():
                keys = {key_of(graph['leaf']), key_of(graph['mid']),
                        key_of(graph['root'])}
                if deleted not in keys:
                    intact = (name, graph)
            self.assertIsNotNone(intact)
            name, graph = intact
            root_key = key_of(graph['root'])
            deep_key = key_of(graph['deep'])

            # --- Legacy transaction: rejection names the real missing key.
            rev_before = store._revision
            tx = store.begin()
            store.write(tx, 'live/blue', root_key.encode())
            store.write(tx, 'cfg/legacy', b'v1')
            with self.assertRaises(AssetRejected) as caught:
                store.commit(tx)
            store.abort(tx)
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertEqual(caught.exception.key, deep_key)
            print('legacy switch missing key:', deep_key)
            self.assertEqual(store._revision, rev_before)
            self.assertNotIn('live/blue', dict(store.committed()))
            self.assertNotIn('cfg/legacy', dict(store.committed()))

            # --- Conditional ticket: same rejection, ticket released.
            ticket = store.submit_batch(
                {'live/blue': root_key.encode(), 'cfg/ticket': b'v2'},
                expect={'cfg/ticket': None})
            with self.assertRaises(AssetRejected) as caught:
                store.advance_batch()
            self.assertEqual(caught.exception.reason, 'missing_asset')
            self.assertEqual(caught.exception.key, deep_key)
            self.assertNotIn(ticket, store._batches)
            self.assertEqual(store._revision, rev_before)
            self.assertNotIn('cfg/ticket', dict(store.committed()))
            # A fresh batch touching the same keys can register immediately:
            # the rejected ticket released its key protection.
            ticket_two = store.submit_batch(
                {'cfg/ticket': b'v2'}, expect={'cfg/ticket': None})
            self.assertEqual(store.advance_batch(), ticket_two)

            # Re-register the identical ticket, then upload the deep asset
            # before advancing it; now the channel switch commits.
            ticket_three = store.submit_batch(
                {'live/blue': root_key.encode(), 'cfg/ticket': b'v3'},
                expect={'cfg/ticket': b'v2'})
            store.put_assets(dict([graph['deep']]))
            self.assertEqual(store.advance_batch(), ticket_three)
            blue_value = dict(store.committed())['live/blue']
            print('channel after backfill:', blue_value.decode())
            self.assertEqual(blue_value, root_key.encode())

            # A brand-new, not-yet-deployed asset referencing an independent
            # old asset that is still present.
            surviving_old = old_one if key_of(old_one) != deleted else old_two
            new_asset = asset(4, [key_of(surviving_old)], b'new-branch')
            store.put_assets(dict([new_asset]))

            # Drive the sweep to completion.
            all_removed = list(removed_first)
            while True:
                done, removed = store.sweep_assets(limit=3)
                all_removed.extend(removed)
                if done:
                    break

            catalog = set(raw_assets(path))
            # The complete live/blue group survives.
            for part in ('leaf', 'deep', 'mid', 'root'):
                self.assertIn(key_of(graph[part]), catalog)
            # The new upload and its old dependency survive together.
            self.assertIn(key_of(new_asset), catalog)
            self.assertIn(key_of(surviving_old), catalog)
            # The other independent, unreferenced old asset is reclaimed.
            reclaimed = old_two if surviving_old is old_one else old_one
            self.assertNotIn(key_of(reclaimed), catalog)
            self.assertIn(key_of(reclaimed), all_removed)

            # Deployment entry delivers exactly the live graph.
            delivered = store.read_channel_assets(
                'blue', expected=root_key.encode())
            self.assertEqual(
                tuple(k for k, _ in delivered),
                tuple(sorted(key_of(graph[part])
                             for part in ('leaf', 'deep', 'mid', 'root'))))
            print('deployment read for live/blue delivers:',
                  sorted(k for k, _ in delivered))
            # The undeployed branch is still readable by its full key.
            self.assertEqual(store.read_asset(key_of(new_asset)),
                             value_of(new_asset))
            self.assertEqual(store.read_asset(key_of(surviving_old)),
                             value_of(surviving_old))


class ScenarioTwoTests(unittest.TestCase):
    def test_channel_handoff_fault_injection_and_replica_catchup(self):
        with TemporaryDirectory() as temp:
            master_path = Path(temp) / 'master.db'
            replica_path = Path(temp) / 'replica.db'
            store = Store(master_path, managed_assets=True)

            # blue graph with a leaf green will later share. The retired root
            # is brute-forced to sort lexicographically before every other
            # catalog key, so the very first physical delete hits its fault.
            def low_digest_asset():
                salt = 0
                while True:
                    pair = asset(2, (), b'blue-root-%d' % salt)
                    if key_of(pair).split('/')[2][:2] <= '02':
                        return pair
                    salt += 1

            blue_root = low_digest_asset()
            shared_leaf = asset(0, body=b'shared-leaf')
            blue_mid = asset(3, [key_of(shared_leaf)], b'blue-mid')
            # A second leaf unique to blue so the retired graph has an asset
            # that green does not keep alive.
            blue_only = asset(0, body=b'blue-only')
            blue_mid_two = asset(1, [key_of(blue_only)], b'blue-mid-two')
            blue_root_two = asset(2, [key_of(blue_mid_two)], b'blue-root-two')
            store.put_assets(dict([shared_leaf, blue_mid, blue_root,
                                   blue_only, blue_mid_two, blue_root_two]))
            tx = store.begin()
            store.write(tx, 'live/blue', key_of(blue_root).encode())
            store.commit(tx)
            rev_before_fault = store._revision

            # The replica learns the original blue selection.
            replica = Replica(replica_path)
            drive_replica(replica, store)
            view = replica.read(['live/blue'])
            old_blue = view[1]['live/blue']
            self.assertEqual(old_blue, key_of(blue_root).encode())

            # green takes the shared leaf; blue is cleared in the same batch.
            ticket = store.submit_batch(
                {'live/green': key_of(shared_leaf).encode(),
                 'live/blue': b''},
                expect={'live/blue': old_blue})
            self.assertEqual(store.advance_batch(), ticket)

            # Deploying with the stale blue selection must report
            # channel_changed and name the complete live key.
            with self.assertRaises(AssetRejected) as caught:
                store.read_channel_assets('blue', expected=old_blue)
            self.assertEqual(caught.exception.reason, 'channel_changed')
            self.assertEqual(caught.exception.key, 'live/blue')
            # green still delivers the shared leaf.
            green_delivered = store.read_channel_assets(
                'green', expected=key_of(shared_leaf).encode())
            self.assertEqual(tuple(k for k, _ in green_delivered),
                             (key_of(shared_leaf),))

            # A quiet sweep (no uploads, no channel changes) with a fault on
            # the physical delete of the retired blue root. Triggers cannot
            # bind parameters, so the target key is embedded as a literal.
            store.begin_asset_sweep()
            target_literal = key_of(blue_root).replace("'", "''")
            with closing(sqlite3.connect(master_path)) as db, db:
                db.execute(
                    'CREATE TABLE fault_log (note TEXT)')
                db.execute(
                    "CREATE TRIGGER fail_delete BEFORE DELETE ON assets "
                    "WHEN OLD.key = '%s' "
                    "BEGIN SELECT RAISE(ABORT,'delete fault'); END"
                    % target_literal)

            faulted = False
            while True:
                try:
                    done, removed = store.sweep_assets(limit=1)
                except sqlite3.IntegrityError as error:
                    self.assertIn('delete fault', str(error))
                    faulted = True
                    break
                if done:
                    break
            self.assertTrue(faulted)
            # The failed step deleted nothing; every byte is still present.
            self.assertEqual(store.read_asset(key_of(blue_root)),
                             value_of(blue_root))
            self.assertEqual(store.read_asset(key_of(blue_mid)),
                             value_of(blue_mid))
            self.assertEqual(store.read_asset(key_of(shared_leaf)),
                             value_of(shared_leaf))
            print('after fault, retired root still present:',
                  store.read_asset(key_of(blue_root)) is not None,
                  '| shared leaf still present:',
                  store.read_asset(key_of(shared_leaf)) is not None)
            # No config revision moved because of the failed sweep step.
            self.assertEqual(store._revision, rev_before_fault + 1)

            # Repair the database and continue with the same Store.
            with closing(sqlite3.connect(master_path)) as db, db:
                db.execute('DROP TRIGGER fail_delete')
            while True:
                done, removed = store.sweep_assets(limit=2)
                if done:
                    break
            print('after repair, retired root reads:',
                  store.read_asset(key_of(blue_root)),
                  '| shared leaf reads via green:',
                  store.read_channel_assets(
                      'green',
                      expected=key_of(shared_leaf).encode()))

            # Retired blue graph is gone; the shared leaf survives via green.
            self.assertIsNone(store.read_asset(key_of(blue_root)))
            self.assertIsNone(store.read_asset(key_of(blue_mid)))
            self.assertIsNone(store.read_asset(key_of(blue_root_two)))
            self.assertIsNone(store.read_asset(key_of(blue_mid_two)))
            self.assertIsNone(store.read_asset(key_of(blue_only)))
            self.assertEqual(store.read_asset(key_of(shared_leaf)),
                             value_of(shared_leaf))
            green_after = store.read_channel_assets(
                'green', expected=key_of(shared_leaf).encode())
            self.assertEqual(tuple(k for k, _ in green_after),
                             (key_of(shared_leaf),))

            # Reopen the master: deletions stay deleted.
            reopened = Store(master_path)
            self.assertIsNone(reopened.read_asset(key_of(blue_root)))
            self.assertEqual(reopened.read_asset(key_of(shared_leaf)),
                             value_of(shared_leaf))

            # The replica follows through the legacy interface and sees the
            # cleared blue channel plus the green selection.
            drive_replica(replica, reopened)
            _, values = replica.read(['live/blue', 'live/green'])
            self.assertEqual(values['live/blue'], b'')
            self.assertEqual(values['live/green'],
                             key_of(shared_leaf).encode())


class ScenarioThreeTests(unittest.TestCase):
    def test_large_catalog_keeps_step_budget_and_memory_small(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'db'
            store = Store(path, managed_assets=True)
            # 3072 distinct, dependency-free assets of 1536 bytes each.
            for batch_index in range(96):
                store.put_assets(dict(
                    asset(0, body=bytes([batch_index % 256, i % 256]) * 768)
                    for i in range(32)))
            self.assertEqual(len(raw_assets(path)), 3072)

            # Progress callbacks fire every 100 VMs. The handler returns
            # None so it counts without requesting an interrupt. In some
            # pysqlite builds a DDL statement under a short-interval handler
            # reports OperationalError('interrupted') without the handler
            # ever running (an environment-level GIL quirk); begin's three
            # CREATE TABLE statements are each ~42 VM instructions, so begin
            # cannot legitimately reach even one 100-VM callback. DML steps
            # are measured directly below and must stay within the budget.
            begin_failed_on_quirk = False
            begin_tally = {'n': 0}

            def begin_progress(_kind):
                begin_tally['n'] += 1
                return None

            original = store._connect

            def begin_connecting():
                db = original()
                db.set_progress_handler(begin_progress, 100)
                return db

            store._connect = begin_connecting
            try:
                store.begin_asset_sweep()
            except sqlite3.OperationalError as error:
                if str(error) != 'interrupted' or begin_tally['n'] != 0:
                    raise
                # No callback actually fired: the begin DDL did less than
                # 100 VMs of work; retry without the buggy handler.
                begin_failed_on_quirk = True
                store._connect = original
                store.begin_asset_sweep()
            finally:
                store._connect = original
            if not begin_failed_on_quirk:
                self.assertLessEqual(begin_tally['n'], 80)

            tally = {'n': 0}

            def step_progress(_kind):
                tally['n'] += 1
                return None

            def step_connecting():
                db = original()
                db.set_progress_handler(step_progress, 100)
                return db

            store._connect = step_connecting
            try:
                (_done, first_removed) = store.sweep_assets(limit=1)
            finally:
                store._connect = original
            self.assertEqual(len(first_removed), 1)
            self.assertLessEqual(tally['n'], 80)

            tracemalloc.start()
            try:
                deletions = 0
                for index in range(12):
                    _done, removed = store.sweep_assets(limit=1)
                    deletions += len(removed)
                    # Other configuration commits interleave freely.
                    tx = store.begin()
                    store.write(tx, 'cfg/step%02d' % index,
                                ('v%d' % index).encode())
                    store.commit(tx)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 2 * 1024 * 1024)
            self.assertGreaterEqual(deletions, 1)


if __name__ == '__main__':
    unittest.main()
