"""On DuckDB a flush is one transaction: stopped half-way, none of its rows are stored."""
import pytest

import tracker.storage as storage_module
from tracker.storage import DuckDBSQLiteBackend

duckdb_only = pytest.mark.skipif(storage_module._BACKEND != "duckdb", reason="SQLite commits once per task already")


class _Killed(BaseException):
    """Stands in for the process going away in the middle of a flush."""


class _DiesAt:
    """A connection that stops the task at the first write to *table*."""

    def __init__(self, con, table):
        self._con, self._table = con, table

    def execute(self, sql, *args):
        if f"INTO {self._table} " in sql:
            raise _Killed()
        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._con, name)


def _count(storage, table):
    con = storage._connect()
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


@duckdb_only
def test_a_flush_stopped_half_way_stores_none_of_its_rows(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    connect = storage._connect
    storage._connect = lambda read_only=False: _DiesAt(connect(read_only), "state_bindings")
    with storage.queueing_step():
        storage._queue_rows("analysis_states", [("s1", "h", "b", "step", "", "t")])
        storage.save_state_artifacts_async("s1", {"a1": "v1"})
        storage.save_state_bindings_async("s1", {"x": "v1"})
    storage.settle()
    storage._connect = connect

    assert (_count(storage, "analysis_states"), _count(storage, "state_artifacts")) == (0, 0)


@duckdb_only
def test_a_statement_that_fails_in_the_transaction_still_gets_the_flush_written(tmp_path):
    """A row stored already makes the ordered tables' plain INSERT fail, which aborts the transaction."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    storage._queue_rows("analysis_states", [("s1", "h", "b", "step", "", "t")])
    storage.settle()
    with storage.queueing_step():
        storage._queue_rows("analysis_states", [("s1", "h", "other", "step", "", "t")])
        storage.save_state_artifacts_async("s1", {"a1": "v1"})
    storage.settle()

    assert _count(storage, "state_artifacts") == 1
    con = storage._connect()
    try:
        assert con.execute("SELECT branch_id FROM analysis_states").fetchall() == [("other",)]
    finally:
        con.close()


@duckdb_only
def test_one_bad_row_in_the_transaction_is_not_logged_once_per_row(tmp_path, monkeypatch):
    """The first failure ends the transaction's attempt; the rows are not each tried in the aborted transaction."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    logged = []
    log = storage_module.log_storage_error
    monkeypatch.setattr(storage_module, "log_storage_error",
                        lambda e, **ctx: logged.append(ctx.get("component")) or log(e, **ctx))
    rows = [(f"as-{i}", "art", "s1", "m", "c", "ref", 1) for i in range(20)]
    rows[7] = ("as-7", "art", "s1", None, "c", "ref", 1)  # mime_type is NOT NULL
    with storage.queueing_step():
        storage._queue_rows("analysis_states", [("s1", "h", "b", "step", "", "t")])
        storage._queue_rows("artifact_states", rows)
    storage.settle()

    assert _count(storage, "artifact_states") == 19
    assert len([c for c in logged if c.startswith("_insert_rows")]) <= 2  # the fallback's own attempts


class _DiesOnceAt(_DiesAt):
    """A connection that stops the task at the first write to *table*, while *left[0]* says so."""

    def __init__(self, con, table, left):
        super().__init__(con, table)
        self._left = left

    def execute(self, sql, *args):
        if self._left[0] and f"INTO {self._table} " in sql:
            self._left[0] -= 1
            raise _Killed()
        return self._con.execute(sql, *args)


def test_a_flush_stopped_half_way_is_queued_again(tmp_path):
    """Both backends: the writer lives on after the stop, so the rows it took are written by the next flush."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    connect, left = storage._connect, [1]
    storage._connect = lambda read_only=False: _DiesOnceAt(connect(read_only), "state_bindings", left)
    with storage.queueing_step():
        storage._queue_rows("analysis_states", [("s1", "h", "b", "step", "", "t")])
        storage.save_state_artifacts_async("s1", {"a1": "v1"})
        storage.save_state_bindings_async("s1", {"x": "v1"})
    storage.settle()
    storage._connect = connect

    assert left == [0]
    assert [_count(storage, t) for t in ("analysis_states", "state_artifacts", "state_bindings")] == [1, 1, 1]
