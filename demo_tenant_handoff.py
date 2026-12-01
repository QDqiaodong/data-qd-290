"""Walkthrough: authorize tenants and hand one tenant to another file.

Run with ``-B`` against a temporary directory. It shows a real process
termination at each boundary, then reopens both files to demonstrate which
side may write the moved tenant and that the other tenants keep working.
"""
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from transactions import NamespaceDenied, Store


def show(title, value):
    print('%-44s %s' % (title + ':', value))


def fill(path):
    source = Store(path, owned_tenants=['blue', 'green'])
    tx = source.begin()
    for index in range(33):
        source.write(tx, 'tenant/blue/k%02d' % index,
                     b'blue-' + str(index).encode())
    source.write(tx, 'tenant/green/g', b'green')
    source.commit(tx)
    return source


def destination(path):
    store = Store(path, owned_tenants=['red', 'blue-ops'])
    tx = store.begin()
    store.write(tx, 'tenant/red/r', b'red')
    store.write(tx, 'tenant/blue-ops/port', b'blue-ops-port')
    store.commit(tx)
    return store


CHILD = '''
import os, sys
sys.path.insert(0, sys.argv[1])
from transactions import Store

src_path, dst_path, stop_at = sys.argv[2:5]

def boundary(point):
    if point == stop_at:
        os._exit(17)          # model a real process crash at this boundary

source = Store(src_path)
dest = Store(dst_path)
source.move_tenant('blue', dest, on_boundary=boundary)
'''


def crash_at(root, src, dst, point):
    subprocess.run(
        [sys.executable, '-I', '-c', textwrap.dedent(CHILD),
         str(Path(__file__).resolve().parent), str(src), str(dst), point],
        check=False, cwd=str(root))


def probe_blue(store, key='tenant/blue/probe'):
    tx = store.begin()
    store.write(tx, key, b'probe')
    try:
        store.commit(tx)
    except NamespaceDenied:
        store.abort(tx)
        return 'denied'
    return 'written'


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        src_path, dst_path = root / 'source.db', root / 'dest.db'
        source = fill(src_path)
        dest = destination(dst_path)
        show('source owns blue+green, dest owns red+blue-ops',
             dict(source.committed())['tenant/green/g'])

        # --- Boundary 1: the process dies before activation. ----------------
        crash_at(root, src_path, dst_path, 'before_activate')
        src1, dst1 = Store(src_path), Store(dst_path)
        show('after before_activate, dest blue',
             probe_blue(dst1))                    # target not authorized
        show('after before_activate, source blue',
             probe_blue(src1))
        # Both other tenants still commit through the ordinary interface.
        tx = src1.begin()
        src1.write(tx, 'tenant/green/g-ok', b'green-ok')
        src1.commit(tx)
        tx = dst1.begin()
        dst1.write(tx, 'tenant/red/r-ok', b'red-ok')
        dst1.commit(tx)
        show('green commit on source', dict(src1.committed())['tenant/green/g-ok'])
        show('red commit on dest', dict(dst1.committed())['tenant/red/r-ok'])

        # --- Boundary 2: the process dies after activation. -----------------
        crash_at(root, src_path, dst_path, 'after_activate')
        src2, dst2 = Store(src_path), Store(dst_path)
        show('after after_activate, dest blue', probe_blue(dst2))
        show('after after_activate, source blue', probe_blue(src2))
        blue = {key: value for key, value in dst2.committed()
                if key.startswith('tenant/blue/')}
        show('dest blue keys', len(blue))
        show('dest tenant/blue/k00', blue['tenant/blue/k00'])
        show('source archived tenant/blue/k00',
             dict(src2.committed())['tenant/blue/k00'])

        # Idempotent retry, then independent tenants keep working.
        show('retry returns', src2.move_tenant('blue', dst2))
        tx = src2.begin()
        src2.write(tx, 'tenant/green/g-final', b'green-final')
        src2.commit(tx)
        tx = dst2.begin()
        dst2.write(tx, 'tenant/red/r-final', b'red-final')
        dst2.commit(tx)
        show('final source green', dict(src2.committed())['tenant/green/g-final'])
        show('final dest red', dict(dst2.committed())['tenant/red/r-final'])


if __name__ == '__main__':
    main()
