"""A step's rows go to the database together: a reader before `settle()` never sees half of a step."""
import threading

import pandas as pd

from tracker import DuckDBSQLiteBackend, RuntimeTracker


def _rt(tmp_path):
    return RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")


def _count(storage, sql, *params):
    con = storage._connect()
    try:
        return con.execute(sql, list(params) if params else []).fetchone()[0]
    finally:
        con.close()


def test_a_flush_during_a_step_writes_none_of_its_rows(tmp_path):
    """The writer may flush while a step is still queueing: its state must not show without its mapping."""
    rt = _rt(tmp_path)
    df = rt.trace_step(func=lambda: pd.DataFrame({"a": [1, 2]}), func_name="load", raw_line="df = load()",
                       args=[], kwargs={})
    rt.storage.settle()
    storage, seen = rt.storage, []
    queue_mapping = storage.save_state_artifacts_async

    def flush_first(state_id, mapping):
        storage._executor.submit(storage._flush_rows).result()  # the writer gets its turn here
        seen.append((_count(storage, "SELECT COUNT(*) FROM analysis_states WHERE state_id = ?", state_id),
                     _count(storage, "SELECT COUNT(*) FROM state_artifacts WHERE state_id = ?", state_id)))
        queue_mapping(state_id, mapping)

    storage.save_state_artifacts_async = flush_first
    rt.trace_step(func=lambda d: d.assign(b=1), func_name="add", raw_line="df2 = add(df)", args=[df], kwargs={})
    storage.settle()

    assert seen == [(0, 0)], "the state was stored before its mapping"
    assert _count(storage, "SELECT COUNT(*) FROM state_artifacts WHERE state_id = ?", rt._current_state_id) == 2


def test_a_long_step_is_not_split_between_flushes(tmp_path):
    """More rows than one flush takes: a step's rows still go in together."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    count = storage._FLUSH_ROWS + 1
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    try:
        with storage.queueing_step():
            storage.save_state_artifacts_async("s1", {f"art-{i}": f"v-{i}" for i in range(count)})
        seen = storage._executor.submit(_count, storage, "SELECT COUNT(*) FROM state_artifacts")
    finally:
        gate.set()

    assert seen.result() == count
    storage.settle()


def test_rows_queued_outside_a_step_are_still_written_in_parts(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    count = storage._FLUSH_ROWS + 1
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    storage.save_state_artifacts_async("s1", {f"art-{i}": f"v-{i}" for i in range(count)})
    seen = storage._executor.submit(_count, storage, "SELECT COUNT(*) FROM state_artifacts")
    gate.set()

    assert seen.result() == storage._FLUSH_ROWS
    storage.settle()
    assert _count(storage, "SELECT COUNT(*) FROM state_artifacts") == count


def test_a_checkout_straight_after_a_step_finds_its_state(tmp_path):
    rt = _rt(tmp_path)
    rt.trace_step(func=lambda: pd.DataFrame({"a": [1]}), func_name="load", raw_line="df = load()", args=[], kwargs={})
    rt.storage.settle()
    storage, gate = rt.storage, threading.Event()
    flush = storage._flush_rows

    def slow_flush():  # the writer is slow: nothing of the next step is stored yet when the checkout reads
        gate.wait(10)
        flush()

    storage._flush_rows = slow_flush
    timer = threading.Timer(0.3, gate.set)
    timer.start()
    try:
        rt.trace_step(func=lambda: pd.DataFrame({"a": [2]}), func_name="load", raw_line="df = load()",
                      args=[], kwargs={})
        state = rt._current_state_id
        rt.checkout(state)
    finally:
        gate.set()
        timer.cancel()

    assert rt._current_state_id == state
