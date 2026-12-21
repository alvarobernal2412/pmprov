"""
On DuckDB a batch of queued rows is written as one table.

A step queues one row for every artifact it left untouched, so a long session queues thousands of rows per action.
Bound values cost DuckDB about 0.2 ms a row; the same rows handed over as a table cost a few milliseconds. What is
stored must not depend on the way it was written.
"""
import threading

import pytest

import tracker.storage as storage_module
from tracker.storage import DuckDBSQLiteBackend

duckdb_only = pytest.mark.skipif(storage_module._BACKEND != "duckdb", reason="the table path is DuckDB's")

ROWS = {
    "artifacts": lambda i: (f"art-{i}", "h", f"name {i}" if i % 3 else "", "dataframe"),
    "artifact_states": lambda i: (f"as-{i}", f"art-{i % 5}", f"s-{i % 9}", "application/x-pmprov-ui-alias+json",
                                  "sha256:" + "a" * 64, rf"C:\some where\artifacts\s-{i % 9}.links.ui_alias.json", 2**31 - 1 - i),
    "state_bindings": lambda i: (f"s-{i}", f"name_{i}", f"as-{i}"),
    "parameter_values": lambda i: (f"pv-{i}", f"step-{i % 4}", "f:x", "scalar", '{"value": "ü \\" \' , \\n"}'),
}


def _stored(tmp_path, name, table_rows: int) -> dict:
    original = DuckDBSQLiteBackend._TABLE_ROWS
    DuckDBSQLiteBackend._TABLE_ROWS = table_rows
    try:
        storage = DuckDBSQLiteBackend(db_path=tmp_path / f"{name}.db", artifact_dir=tmp_path / name)
        gate = threading.Event()
        storage._executor.submit(gate.wait)
        for table, row in ROWS.items():
            storage._queue_rows(table, [row(i) for i in range(150)])
        gate.set()
        storage._executor.submit(lambda: None).result()
        con = storage._connect()
        try:
            return {table: sorted(con.execute(f"SELECT * FROM {table}").fetchall()) for table in ROWS}
        finally:
            con.close()
    finally:
        DuckDBSQLiteBackend._TABLE_ROWS = original


@duckdb_only
def test_rows_written_as_a_table_are_the_rows_written_one_by_one(tmp_path):
    as_table, bound = _stored(tmp_path, "table", 1), _stored(tmp_path, "bound", 10**9)

    assert as_table == bound
    assert [len(rows) for rows in as_table.values()] == [150] * 4


@duckdb_only
def test_a_batch_is_written_with_one_statement(tmp_path, monkeypatch):
    calls = []
    table = DuckDBSQLiteBackend._insert_table
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    writer = storage._executor._thread

    def counted(con, name, width, rows):
        if threading.current_thread() is writer:  # not the writer of an earlier test's storage, still draining
            calls.append((name, len(rows)))
        return table(con, name, width, rows)

    monkeypatch.setattr(DuckDBSQLiteBackend, "_insert_table", staticmethod(counted))
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    storage._queue_rows("artifact_states", [ROWS["artifact_states"](i) for i in range(300)])
    gate.set()
    storage._executor.submit(lambda: None).result()

    assert calls == [("artifact_states", 300)]


@duckdb_only
def test_a_stored_row_queued_again_is_replaced(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    for size in (1, 2):
        storage._queue_rows("artifact_states", [(f"as-{i}", "art", "s", "m", "c", "ref", size) for i in range(60)])
        storage._executor.submit(lambda: None).result()
    con = storage._connect()
    try:
        assert con.execute("SELECT COUNT(*), MIN(size_bytes), MAX(size_bytes) FROM artifact_states").fetchone() == (60, 2, 2)
    finally:
        con.close()


def test_settle_waits_for_every_queued_row(tmp_path):
    """A flush writes a part of a long backlog and queues the rest behind what came meanwhile: `settle` waits for all of it."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    count = storage._FLUSH_ROWS * 3 + 7
    storage._queue_rows("artifact_states", [(f"as-{i}", "art", "s", "m", "c", "ref", 1) for i in range(count)])
    gate.set()
    storage.settle()
    con = storage._connect()
    try:
        assert con.execute("SELECT COUNT(*) FROM artifact_states").fetchone()[0] == count
    finally:
        con.close()


def test_settle_does_not_return_while_the_last_flush_is_writing(tmp_path, monkeypatch):
    """A flush clears the queued flag when it starts, not when it has stored its rows: `settle` must not read that as done."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    gate, second_flush_writing, finish_write, settle_may_look, settle_waiting = (threading.Event() for _ in range(5))
    settle_thread = []

    class HoldSettle:
        """The pending lock; the settling thread waits before each use, so the writer is ahead of it."""

        def __init__(self, lock):
            self._lock = lock

        def __enter__(self):
            if settle_waiting.is_set() and threading.get_ident() == settle_thread[0].ident:
                settle_may_look.wait()
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    calls, insert = [], DuckDBSQLiteBackend._insert_rows

    def blocking_insert(con, table, width, rows):
        if threading.current_thread() is not storage._executor._thread:  # an earlier test's storage, still draining
            return insert(con, table, width, rows)
        calls.append(len(rows))
        if len(calls) == 2:  # the second, last flush
            second_flush_writing.set()
            finish_write.wait()
        insert(con, table, width, rows)

    monkeypatch.setattr(DuckDBSQLiteBackend, "_insert_rows", staticmethod(blocking_insert))
    storage._pending_lock = HoldSettle(storage._pending_lock)
    submit = storage._executor.submit

    def submit_and_note(function, /, *args, **kwargs):
        future = submit(function, *args, **kwargs)
        if settle_thread and threading.get_ident() == settle_thread[0].ident:
            settle_waiting.set()  # from here on, what `settle` does after its task ran is held back
        return future

    storage._executor.submit = submit_and_note
    storage._executor.submit(gate.wait)
    count = storage._FLUSH_ROWS + 1
    storage._queue_rows("artifact_states", [(f"as-{i}", "art", "s", "m", "c", "ref", 1) for i in range(count)])
    settling = threading.Thread(target=storage.settle)
    settle_thread.append(settling)
    settling.start()
    assert settle_waiting.wait(10)
    gate.set()
    assert second_flush_writing.wait(10)
    settle_may_look.set()
    settling.join(0.3)
    still_waiting = settling.is_alive()
    finish_write.set()
    settling.join(10)

    assert still_waiting, "settle returned while the last flush had not stored its rows"
    con = storage._connect()
    try:
        assert con.execute("SELECT COUNT(*) FROM artifact_states").fetchone()[0] == count
    finally:
        con.close()


def test_settle_opens_no_connection_when_nothing_is_queued(tmp_path, monkeypatch):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    storage.settle()
    module = storage_module._duckdb if storage_module._BACKEND == "duckdb" else storage_module._sqlite3
    opened, connect = [], module.connect
    monkeypatch.setattr(module, "connect", lambda *a, **k: opened.append(1) or connect(*a, **k))

    storage.settle()

    assert opened == []
