"""Walkthrough: trial-run branches, conflict cleanup and SQLite retry.

Run with ``-B`` against a temporary directory. It prints the branch view and
the live production values, shows a conflict key, a blocked-key promotion and
a real SQLite fault that keeps the branch retryable, then confirms the replica
picks up the single promoted revision in two pages.
"""
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import BranchRejected, Replica, Store


def show(title, value):
    print('%-40s %s' % (title + ':', value))


def seed(store, values):
    tx = store.begin()
    for key, value in values.items():
        store.write(tx, key, value)
    store.commit(tx)


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        master = root / 'config.db'
        store = Store(master)
        seed(store, {'service.body': b'v1', 'service.version': b'1',
                     'service.port': b'80'})

        base = store.fork_branch(
            'trial', ['service.body', 'service.version', 'service.port'])
        show('branch base revision', base)
        store.edit_branch('trial', {
            'service.body': b'v2',
            'service.version': b'2',
            'service.port': b'8080',
        })
        show('branch view', store.read_branch(
            'trial', ['service.body', 'service.version', 'service.port']))

        # Production moves on after the fork: an unrelated key, and one
        # selected key changed by someone else to a third value.
        seed(store, {'service.version': b'1-prod', 'unrelated': b'kept'})
        show('production after fork', {
            key: dict(store.committed())[key]
            for key in ('service.body', 'service.version', 'unrelated')})

        try:
            store.promote_branch('trial')
        except BranchRejected as error:
            show('promotion rejected', (error.reason, error.key))
            # Clear only the conflicting proposal, keep the rest.
            store.edit_branch('trial', {error.key: None})

        # An old transaction holds a still-pending write key.
        holder = store.begin()
        store.write(holder, 'service.port', b'80-staged')
        try:
            store.promote_branch('trial')
        except BranchRejected as error:
            show('promotion blocked', (error.reason, error.key))
        store.abort(holder)

        # Inject a real SQLite failure on one of the pending writes.
        with closing(sqlite3.connect(master)) as db, db:
            db.execute(
                "CREATE TRIGGER fail_body BEFORE INSERT ON records "
                "WHEN NEW.key='service.body' "
                "BEGIN SELECT RAISE(ABORT,'injected'); END")
            db.execute(
                "CREATE TRIGGER fail_body_up BEFORE UPDATE ON records "
                "WHEN NEW.key='service.body' "
                "BEGIN SELECT RAISE(ABORT,'injected'); END")
        try:
            store.promote_branch('trial')
        except sqlite3.Error as error:
            show('promotion faulted', error)
        show('production unchanged after fault',
             dict(store.committed())['service.body'])
        show('branch draft survives', store.read_branch(
            'trial', ['service.body', 'service.port'])[1])

        # Repair and retry the same branch; latest production is rechecked.
        with closing(sqlite3.connect(master)) as db, db:
            db.execute('DROP TRIGGER fail_body')
            db.execute('DROP TRIGGER fail_body_up')
        revision = store.promote_branch('trial')
        show('promoted revision', revision)
        show('production after promote', dict(store.committed()))

        # The replica pulls the one promoted revision in two pages.
        replica = Replica(root / 'replica.db')
        names = ['service.body', 'service.version', 'service.port']
        outcomes = []
        while True:
            outcome = replica.step(store, limit=1)
            outcomes.append(outcome)
            if outcome in ('published', 'idle'):
                break
        show('replica step outcomes', outcomes)
        show('replica view', replica.read(names))


if __name__ == '__main__':
    main()
