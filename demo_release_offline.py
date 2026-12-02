"""Minimal end-to-end walkthrough of the offline release delivery path.

The master side captures a fixed moment into a package and exports only the
manifest plus paginated ``(key, bytes)`` pages into a plain bundle directory
(manifest JSON + one base64 page JSON per page). That directory is the whole
thing an operator carries into the isolated machine. The target side opens
its own SQLite file with a byte quota, prepares the manifest, streams the
pages into ``stage_release`` and activates atomically.

The script also shows the two continuation paths an operator needs:
``DeploymentRejected('capacity')`` with the real ``required`` and
``DeploymentRejected('missing_asset', key)`` followed by fetching the missing
page row and retrying.

Run:  python3 -B demo_release_offline.py
"""
import base64
import hashlib
import json
import tempfile
from pathlib import Path

from transactions import DeploymentRejected, DeploymentTarget, Store


def make_asset(rank, deps=(), body=b'body'):
    value = ','.join(deps).encode('ascii') + b'\n' + body
    return 'asset/%d/%s' % (rank, hashlib.sha256(value).hexdigest()), value


def export_bundle(store, name, channels, bundle_dir, *, page_limit=8):
    """Capture on the master and write the transportable bundle files."""
    manifest = store.capture_release(name, channels)
    bundle = Path(bundle_dir)
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / 'manifest.json').write_text(json.dumps({
        'revision': manifest['revision'],
        'channels': manifest['channels'],
        'assets': [list(entry) for entry in manifest['assets']],
    }))
    page_index = 0
    offset = 0
    while True:
        rows, done = store.read_release_page(
            name, offset=offset, limit=page_limit)
        (bundle / ('page-%03d.json' % page_index)).write_text(json.dumps(
            {'rows': [[key, base64.b64encode(value).decode('ascii')]
                      for key, value in rows]}))
        page_index += 1
        offset += len(rows)
        if done:
            break
    return manifest, page_index


def import_bundle(target, bundle_dir):
    """Prepare the manifest and stage every bundle page on the target."""
    bundle = Path(bundle_dir)
    raw = json.loads((bundle / 'manifest.json').read_text())
    manifest = {
        'revision': raw['revision'],
        'channels': raw['channels'],
        'assets': [tuple(entry) for entry in raw['assets']],
    }
    missing = target.begin_release(manifest)
    staged = 0
    for page_file in sorted(bundle.glob('page-*.json')):
        payload = json.loads(page_file.read_text())
        rows = [(key, base64.b64decode(encoded))
                for key, encoded in payload['rows']]
        target.stage_release(rows)
        staged += len(rows)
    return manifest, missing, staged


def show(title, value):
    print('%-52s %s' % (title + ':', value))


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        master_path = root / 'master.db'
        target_path = root / 'target.db'
        bundle_dir = root / 'release-bundle'

        # --- Master fixture: blue and green with real multi-layer graphs. --
        leaf = make_asset(0, body=b'blue-deep-leaf')
        mid = make_asset(1, [leaf[0]], b'blue-middle')
        blue_root = make_asset(2, [mid[0]], b'blue-root-v1')
        green_leaf = make_asset(0, body=b'green-leaf')
        green_root = make_asset(1, [green_leaf[0]], b'green-root')
        idle = make_asset(0, body=b'an-unrelated-idle-asset')
        master = Store(master_path, managed_assets=True)
        master.put_assets(dict([leaf, mid, blue_root, green_leaf,
                                green_root, idle]))
        tx = master.begin()
        master.write(tx, 'live/blue', blue_root[0].encode())
        master.write(tx, 'live/green', green_root[0].encode())
        master.commit(tx)
        print('=== master export ===')
        show('master revision', master._revision)

        # Boundary quota for the later candidate test: active P1 footprint
        # plus one new root that reuses the shared middle layer.
        p1_total = sum(len(pair[1]) for pair in
                        (leaf, mid, blue_root, green_leaf, green_root))
        reuse_root = make_asset(2, [mid[0]], b'blue-root-v2')
        fresh_leaf_a = make_asset(0, body=b'fresh-a' * 40)
        fresh_leaf_b = make_asset(0, body=b'fresh-b' * 40)
        fresh_mid = make_asset(1, [fresh_leaf_a[0], fresh_leaf_b[0]],
                                b'fresh-mid')
        fresh_root = make_asset(2, [fresh_mid[0]], b'fresh-root')
        quota = p1_total + len(reuse_root[1])

        # --- Export the first package into the carryable bundle. ----------
        manifest, pages = export_bundle(
            master, 'rel-blue-green', ['blue', 'green'], bundle_dir)
        show('captured revision', manifest['revision'])
        show('channel selections', manifest['channels'])
        show('manifest assets', len(manifest['assets']))
        show('bundle page files', pages)
        show('bundle files', sorted(p.name for p in bundle_dir.iterdir()))

        # --- Isolated target: quota fixed at creation. --------------------
        print('\n=== isolated target install ===')
        target = DeploymentTarget(target_path, capacity_bytes=quota)
        show('read_release before first install',
             target.read_release(['blue', 'green']))
        _bundle_manifest, missing, staged = import_bundle(
            target, bundle_dir)
        show('begin_release missing keys', len(missing))
        show('rows staged from pages', staged)
        revision = target.activate_release()
        show('activate returned source revision', revision)
        view = target.read_release(['blue', 'green'])
        show('read_release revision', view[0])
        show('read_release selections', view[1])
        show('read_release asset count', len(view[2]))
        show('blue root bytes intact',
             dict(view[2])[blue_root[0]] == blue_root[1])
        # Reopen the target file like a restarted deployment host.
        reopened = DeploymentTarget(target_path)
        show('reopened target revision',
             reopened.read_release(['blue', 'green'])[0])

        # --- Capacity continuation: the expensive candidate is refused. --
        print('\n=== capacity boundary ===')
        master.drop_release('rel-blue-green')  # free a package slot
        master.put_assets(dict([reuse_root, fresh_leaf_a, fresh_leaf_b,
                                fresh_mid, fresh_root]))
        tx = master.begin()
        master.write(tx, 'live/blue', reuse_root[0].encode())
        master.commit(tx)
        cand_a = master.capture_release('cand-reuse', ['blue', 'green'])
        tx = master.begin()
        master.write(tx, 'live/blue', fresh_root[0].encode())
        master.commit(tx)
        cand_b = master.capture_release('cand-fresh', ['blue', 'green'])
        required_b = (p1_total + len(fresh_root[1]) + len(fresh_mid[1])
                      + len(fresh_leaf_a[1]) + len(fresh_leaf_b[1]))
        try:
            target.begin_release(cand_b)
        except DeploymentRejected as error:
            show('expensive candidate rejection', error.reason)
            show('real required bytes', error.required)
            show('target quota', quota)
            assert error.required == required_b
        # The cheap candidate is admitted at the boundary and only misses its
        # brand-new root (the shared middle/leaves already live on the target).
        missing_a = target.begin_release(cand_a)
        show('cheap candidate missing', [key[:24] for key in missing_a])
        assert missing_a == (reuse_root[0],)

        # --- Missing-piece continuation: activate names the missing key. ---
        print('\n=== missing asset continuation ===')
        try:
            target.activate_release()
        except DeploymentRejected as error:
            show('activation rejection', error.reason)
            show('missing key', error.key)
            assert error.reason == 'missing_asset'
            assert error.key == reuse_root[0]
        show('active blue still',
             target.read_release(['blue', 'green'])[1]['blue'][:24])
        # The operator fetches the one missing page row (here the root pair)
        # and stages it; the pending package is still waiting.
        target.stage_release([(reuse_root[0], reuse_root[1])])
        new_revision = target.activate_release()
        view_new = target.read_release(['blue', 'green'])
        show('retry activate revision', new_revision)
        show('new active blue', view_new[1]['blue'])
        show('new blue root bytes intact',
             dict(view_new[2])[reuse_root[0]] == reuse_root[1])
        print('\ndemo complete: bundle transport, quota rejection with '
              'required, missing-key continuation and offline activation '
              'all succeeded.')


if __name__ == '__main__':
    main()
