from pathlib import Path
from tempfile import TemporaryDirectory

from transactions import DeadlockVictim, Store, WriteResult


def exercise(path):
    db = Store(path)
    older, newer = db.begin(), db.begin()
    assert db.write(older, 'A', b'old-a').staged
    assert db.write(newer, 'B', b'new-b').staged
    waiting = db.write(older, 'B', b'old-b')
    cycle = db.write(newer, 'A', b'new-a')
    try:
        db.commit(newer)
    except DeadlockVictim as error:
        rejected = error.args[0]
        db.abort(newer)
    else:
        raise AssertionError('deadlock victim committed')
    assert db.committed() == ()
    assert db.write(older, 'B', b'old-b').staged
    db.commit(older)
    return waiting, cycle, rejected, Store(path).committed()


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        result = exercise(Path(temp) / 'transactions.db')
        assert result == (WriteResult(False), WriteResult(False, 2), 2,
                          (('A', b'old-a'), ('B', b'old-b'))), result
        print('waiting=%s cycle=%s refused=%s committed=%s' % result)
