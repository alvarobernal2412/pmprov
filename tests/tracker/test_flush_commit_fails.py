"""A flush whose commit fails loses nothing: its rows are queued again, and the next flush (or settle) stores them.

SQLite: the commit of the writer's session connection fails; DuckDB: the COMMIT statement of the flush's transaction.
"""
import threading

import pandas as pd
import pytest

import tracker.storage as storage_module
from tracker import DuckDBSQLiteBackend, RuntimeTracker

sqlite_only = pytest.mark.skipif(storage_module._BACKEND != "sqlite", reason="the session commit is SQLite's")


class _CommitFails:
    """The writer's session connection; the commit that follows a write of mapping rows fails *failures[0]* times."""

    def __init__(self, con, failures):
        self._con, self._failures, self._armed = con, failures, False

    def execute(self, sql, *args):
        if "state_artifacts" in sql:
            self._armed = True
        return self._con.execute(sql, *args)

    def commit(self):
        if self._armed and self._failures[0] > 0:
            self._armed = False
            self._failures[0] -= 1
            raise storage_module._sqlite3.OperationalError("database is locked")
        self._con.commit()

    def __getattr__(self, name):
        return getattr(self._con, name)


def _tracker(tmp_path, monkeypatch, failures):
    rt = RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")
    rt.storage.settle()
    storage, begin, left = rt.storage, rt.storage._begin_session, [failures]

    def begin_session():
        begin()
        storage._session_con = _CommitFails(storage._session_con, left)

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    return rt, left


def _stored(storage, table, column, value):
    con = storage._connect()
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (value,)).fetchone()[0]
    finally:
        con.close()


def _settles(storage, seconds=20) -> bool:
    thread = threading.Thread(target=storage.settle, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


@sqlite_only
def test_a_step_whose_commit_fails_once_is_stored_in_full(tmp_path, monkeypatch):
    rt, _left = _tracker(tmp_path, monkeypatch, failures=1)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [1]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    state = rt._current_state_id
    assert _settles(rt.storage)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [2]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])  # the same operation again
    assert _settles(rt.storage)

    step = rt.storage.load_state_detail(state)
    assert _stored(rt.storage, "analysis_states", "state_id", state) == 1
    assert _stored(rt.storage, "state_artifacts", "state_id", state) == 1
    assert _stored(rt.storage, "operations", "name", "make_a") == 1
    assert step["func_name"] == "make_a" and step["operation"]["name"] == "make_a"


@sqlite_only
def test_a_commit_that_keeps_failing_does_not_hang_settle_and_is_stored_later(tmp_path, monkeypatch):
    rt, left = _tracker(tmp_path, monkeypatch, failures=10**6)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [1]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    state = rt._current_state_id

    assert _settles(rt.storage)
    assert _stored(rt.storage, "analysis_states", "state_id", state) == 0
    left[0] = 0  # the database works again
    assert _settles(rt.storage)
    assert _stored(rt.storage, "state_artifacts", "state_id", state) == 1


duckdb_only = pytest.mark.skipif(storage_module._BACKEND != "duckdb", reason="the COMMIT statement is DuckDB's")


class _CommitStatementFails:
    """A connection whose COMMIT statement (the end of a DuckDB flush's transaction) fails while *failing[0]*."""

    def __init__(self, con, failing):
        self._con, self._failing = con, failing

    def execute(self, sql, *args):
        if self._failing[0] and sql.strip().upper() == "COMMIT":
            self._failing[0] -= 1
            raise storage_module._duckdb.IOException("the disk is full")
        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._con, name)


def _duckdb_tracker(tmp_path, monkeypatch, failures):
    rt = RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")
    rt.storage.settle()
    connect, left = rt.storage._connect, [failures]
    monkeypatch.setattr(rt.storage, "_connect", lambda read_only=False: _CommitStatementFails(connect(read_only), left))
    return rt, left


@duckdb_only
def test_a_step_whose_duckdb_commit_fails_once_is_stored_in_full(tmp_path, monkeypatch):
    rt, _left = _duckdb_tracker(tmp_path, monkeypatch, failures=1)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [1]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    state = rt._current_state_id
    assert _settles(rt.storage)

    assert _stored(rt.storage, "analysis_states", "state_id", state) == 1
    assert _stored(rt.storage, "state_artifacts", "state_id", state) == 1
    assert _stored(rt.storage, "operations", "name", "make_a") == 1


@duckdb_only
def test_a_duckdb_commit_that_keeps_failing_does_not_hang_settle_and_is_stored_later(tmp_path, monkeypatch):
    rt, left = _duckdb_tracker(tmp_path, monkeypatch, failures=10**6)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [1]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    state = rt._current_state_id

    assert _settles(rt.storage)
    assert _stored(rt.storage, "analysis_states", "state_id", state) == 0
    left[0] = 0  # the database works again
    assert _settles(rt.storage)
    assert _stored(rt.storage, "state_artifacts", "state_id", state) == 1
