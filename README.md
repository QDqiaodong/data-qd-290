# Key-write transactions with deadlock recovery

`Store.begin` opens an application transaction. `write` takes an exclusive key lock and stages bytes. When a key is held elsewhere it returns a waiting result, and the caller retries the pending key. If a request closes a waits-for cycle, the store aborts the newest member, discards its staged bytes, and reports its ID. The victim sees `DeadlockVictim` on later writes or commit until acknowledged with `abort`.

`commit` applies every staged key in one SQLite transaction and releases locks only after commit succeeds. A failed SQLite commit leaves the application transaction available for retry or explicit abort. `committed` reports only durable database rows. Use one coordinating `Store` per file, with trusted participants writing through it. Locks and staged operations are process-local, and pending waiters retry rather than receiving an automatic grant. Fixtures use synthetic keys and a temporary database.

Python 3.9+ and the standard library.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

```text
waiting=WriteResult(staged=False, victim=None) cycle=WriteResult(staged=False, victim=2) refused=2 committed=(('A', b'old-a'), ('B', b'old-b'))
```
