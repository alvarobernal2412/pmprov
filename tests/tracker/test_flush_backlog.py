"""A backlog larger than one flush whose commit fails: the flushes do not chain, `settle` returns, nothing is lost."""
import threading
import time

from tracker.storage import DuckDBSQLiteBackend


class _CommitFails:
    """The writer's session connection; its commit fails (SQLite: commit(), DuckDB: COMMIT) while *failing[0]*."""

    def __init__(self, con, failing):
        self._con, self._failing = con, failing

    def execute(self, sql, *args):
        if self._failing[0] and sql.strip().upper() == "COMMIT":
            raise RuntimeError("the disk is full")
        return self._con.execute(sql, *args)

    def commit(self):
        if self._failing[0]:
            raise RuntimeError("the disk is full")
        self._con.commit()

    def __getattr__(self, name):
        return getattr(self._con, name)


def _storage(tmp_path, monkeypatch):
    storage, failing = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), [False]
    begin = storage._begin_session

    def begin_session():
        begin()
        storage._session_con = _CommitFails(storage._session_con, failing)

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    return storage, failing


def _count(storage, table):
    con = storage._connect()
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _settles(storage, seconds=20) -> bool:
    thread = threading.Thread(target=storage.settle, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def _bindings(count):
    return [(f"s{i}", "x", f"v{i}") for i in range(count)]


def test_a_backlog_whose_commit_keeps_failing_does_not_spin(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    flushes, flush = [], storage._flush_rows
    storage._flush_rows = lambda: flushes.append(1) or flush()
    failing[0] = True
    try:
        storage._queue_rows("state_bindings", _bindings(2 * storage._FLUSH_ROWS + 1000))
        settled = _settles(storage, seconds=10)
        time.sleep(0.5)
        spun = len(flushes)
    finally:
        failing[0] = False  # a spinning writer stops spinning, so the test process can end
    assert settled
    assert spun <= 3  # the first flush, and the one `settle` asks for
    assert _count(storage, "state_bindings") == 0

    assert _settles(storage)
    assert _count(storage, "state_bindings") == 2 * storage._FLUSH_ROWS + 1000
