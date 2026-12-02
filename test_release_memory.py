"""Acceptance scenario 3: large two-channel graphs streamed with a 3 MiB cap.

Two disjoint channels each reach 64 distinct 60 KiB leaf assets through
multi-layer dependencies (85 assets per channel, inside the 128 limit; 170
package assets total, inside the 256 cap). tracemalloc starts after the
fixture is built and measures capture plus page-by-page export with pages of
four; the caller never retains the whole package.
"""
import hashlib
import tracemalloc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import Store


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


def build_channel(store, salt, channel):
    """Build and upload one 85-asset graph rooted at a rank-3 root."""
    leaves = [
        asset(0, body=('%08d' % i).encode()
              + bytes([salt]) * (60 * 1024 - 8))
        for i in range(64)
    ]
    parents = [
        asset(1, [leaves[4 * j + i][0] for i in range(4)],
              body=('parent-%s-%02d' % (channel, j)).encode())
        for j in range(16)
    ]
    aggregators = [
        asset(2, [parents[4 * j + i][0] for i in range(4)],
              body=('agg-%s-%02d' % (channel, j)).encode())
        for j in range(4)
    ]
    root = asset(3, [aggregators[i][0] for i in range(4)],
                 body=('root-%s' % channel).encode())
    upload_all(store, leaves, batch=4)  # 4 * 60 KiB stays under 256 KiB
    upload_all(store, parents + aggregators + [root])
    return root, leaves


class LargeReleaseMemoryTests(unittest.TestCase):
    def test_capture_and_four_row_pages_stay_under_3_mib(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'big-master.db'
            store = Store(path, managed_assets=True)
            root_a, leaves_a = build_channel(store, 0x41, 'alpha')
            root_b, _leaves_b = build_channel(store, 0x42, 'beta')

            tx = store.begin()
            store.write(tx, 'live/alpha', root_a[0].encode())
            store.write(tx, 'live/beta', root_b[0].encode())
            store.commit(tx)

            # Fixtures are built and resident before measurement starts.
            tracemalloc.start()
            try:
                manifest = store.capture_release('big', ['alpha', 'beta'])
                self.assertEqual(manifest['revision'], store._revision)
                self.assertEqual(len(manifest['assets']), 170)
                expected_bytes = sum(size for _key, size in manifest['assets'])
                self.assertGreater(expected_bytes, 2 * 64 * 60 * 1024 - 1024)

                transferred = 0
                pages = 0
                last_rows = ()
                offset = 0
                while True:
                    rows, done = store.read_release_page(
                        'big', offset=offset, limit=4)
                    pages += 1
                    transferred += sum(len(value) for _key, value in rows)
                    last_rows = rows  # only the final page is retained
                    offset += len(rows)
                    if done:
                        break
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            peak_kib = peak / 1024
            print('\n[scenario3] assets=%d total bytes=%d pages=%d '
                  'python peak=%.1f KiB (limit 3072 KiB)'
                  % (len(manifest['assets']), transferred, pages, peak_kib))
            self.assertLess(peak, 3 * 1024 * 1024)
            # Every manifest byte crossed the page stream exactly once.
            self.assertEqual(transferred, expected_bytes)
            # 170 rows / 4 -> 42 full pages plus a final 2-row page that holds
            # the two rank-3 roots (the lexicographically last keys).
            self.assertEqual(pages, 43)
            self.assertEqual(len(last_rows), 2)
            last_keys = sorted(key for key, _value in last_rows)
            self.assertEqual(set(last_keys), {root_a[0], root_b[0]})
            last_bytes = dict(last_rows)
            self.assertEqual(last_bytes[root_a[0]], root_a[1])
            self.assertEqual(last_bytes[root_b[0]], root_b[1])
            # Spot-check a large leaf's complete content through its page.
            manifest_keys = [key for key, _size in manifest['assets']]
            sample_key, sample_value = leaves_a[0]
            sample_offset = manifest_keys.index(sample_key)
            page_start = (sample_offset // 4) * 4
            spot, spot_done = store.read_release_page(
                'big', offset=page_start, limit=4)
            self.assertIn(sample_key, dict(spot))
            self.assertEqual(dict(spot)[sample_key], sample_value)
            self.assertFalse(spot_done)


if __name__ == '__main__':
    unittest.main(verbosity=2)
