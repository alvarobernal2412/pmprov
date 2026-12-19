"""
A step's own rows are written with the queued rows.

Its state, the step, its operation, its delta and the history's active state were a task, a statement and a commit
each, about 25 ms of the writer's time for every step. They wait in the queue of the bulk rows instead. What is
stored must be what the single writes stored.
"""
import threading
from types import SimpleNamespace

from tracker import RuntimeTracker
from tracker.storage import DuckDBSQLiteBackend

TABLES = ("step_categories", "operation_types", "operations", "analysis_states", "analysis_steps", "deltas",
          "analysis_histories")


def _backend(tmp_path, name="p"):
    return DuckDBSQLiteBackend(db_path=tmp_path / f"{name}.db", artifact_dir=tmp_path / name)


def _records(i: int):
    state = SimpleNamespace(state_id=f"s-{i}", history_id="h", branch_id="b", produced_by_step_id=f"step-{i}",
                            derived_from_state_id=f"s-{i - 1}" if i else None)
    step = SimpleNamespace(step_id=f"step-{i}", input_state_id=f"s-{i - 1}", output_state_id=f"s-{i}",
                           agent_id="agent", env_id="env", operation_id=f"op-{i % 3}")
    operation = SimpleNamespace(operation_id=f"op-{i % 3}", name=f"make {i % 3}", operation_type_id="type",
                                step_category_id="cat" if i % 3 == 1 else None)
    op_type = SimpleNamespace(type_id="type", name="transformation")
    category = SimpleNamespace(category_id="cat", name="filter") if i % 3 == 1 else None
    delta = {"kind": "dataframe", "mutation_type": "copy", "rows_delta": -i, "columns_added": ["ü"],
             "dtype_changes": {"a": ["int64", "float64"]}}
    return state, step, operation, op_type, category, delta


def _rows(storage) -> dict:
    """What the tables hold, without the times of writing and the random ids of the deltas."""
    cut = {"analysis_states": slice(0, 5), "analysis_steps": slice(0, 10), "deltas": slice(1, None),
           "analysis_histories": slice(0, 2)}
    con = storage._connect()
    try:
        stored = {table: con.execute(f"SELECT * FROM {table}").fetchall() for table in TABLES}
    finally:
        con.close()
    stored["analysis_histories"] = [(row[0], row[3]) for row in stored["analysis_histories"]]
    return {table: sorted((tuple(row)[cut.get(table, slice(None))] for row in rows), key=repr)
            for table, rows in stored.items()}


def _history(storage) -> None:
    storage._executor.submit(storage._write_history,
                             SimpleNamespace(history_id="h", name="n", active_state_id="s-root")).result()


def test_the_queued_rows_of_a_step_are_the_rows_the_single_writes_stored(tmp_path):
    queued, single = _backend(tmp_path, "queued"), _backend(tmp_path, "single")
    _history(queued)
    _history(single)
    for i in range(40):
        state, step, operation, op_type, category, delta = _records(i)
        queued.save_state_async(state)
        queued.save_step_async(step, "make", f"x = make({i})", f"fp-{i}" if i % 4 else None, "h")
        queued.save_operation_async(operation, op_type, category)
        queued.save_delta_async(delta, step.step_id)
        queued.update_history_active_state_async("h", state.state_id)
        submit = single._executor.submit
        submit(single._write_state, state)
        submit(single._write_step, step, "make", f"x = make({i})", f"fp-{i}" if i % 4 else None, "h")
        submit(single._write_operation, operation, op_type, category)
        submit(single._write_delta, delta, step.step_id)
        submit(single._update_history_active_state, "h", state.state_id)
    queued.settle()
    single.settle()

    stored = _rows(queued)
    assert stored == _rows(single)
    assert [len(stored[table]) for table in TABLES] == [1, 1, 3, 40, 40, 40, 1]
    assert stored["analysis_histories"] == [("h", "s-39")]


def test_an_operation_that_is_stored_is_not_written_again(tmp_path, monkeypatch):
    written = []
    insert = DuckDBSQLiteBackend._insert_rows
    monkeypatch.setattr(DuckDBSQLiteBackend, "_insert_rows", staticmethod(
        lambda con, table, width, rows: written.append((table, len(rows))) or insert(con, table, width, rows)))
    storage = _backend(tmp_path)
    for _ in range(2):
        for i in range(30):
            _, _, operation, op_type, category, _ = _records(i)
            storage.save_operation_async(operation, op_type, category)
            storage.settle()

    assert sorted(written) == [("operation_types", 1), ("operations", 1), ("operations", 1), ("operations", 1),
                               ("step_categories", 1)]
    assert len(_rows(storage)["operations"]) == 3


def test_an_operation_that_could_not_be_written_is_written_by_the_next_step(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _, _, operation, op_type, _, _ = _records(0)
    insert = DuckDBSQLiteBackend._insert_rows

    def failing(con, table, width, rows):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(DuckDBSQLiteBackend, "_insert_rows", staticmethod(failing))
    storage.save_operation_async(operation, op_type)
    storage.settle()
    assert _rows(storage)["operations"] == []

    monkeypatch.setattr(DuckDBSQLiteBackend, "_insert_rows", staticmethod(insert))
    storage.save_operation_async(operation, op_type)
    storage.settle()
    assert _rows(storage)["operations"] == [("op-0", "make 0", "type", None)]


def test_the_steps_of_a_backlog_take_one_task(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _history(storage)
    tasks = []
    submit = storage._executor.submit
    monkeypatch.setattr(storage._executor, "submit",
                        lambda function, *args, **kwargs: tasks.append(function) or submit(function, *args, **kwargs))
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    for i in range(200):
        state, step, operation, op_type, category, delta = _records(i)
        storage.save_state_async(state)
        storage.save_step_async(step, "make", "x = make()", None, "h")
        storage.save_operation_async(operation, op_type, category)
        storage.save_delta_async(delta, step.step_id)
        storage.update_history_active_state_async("h", state.state_id)
    queued = len(tasks)
    gate.set()
    storage.settle()

    assert queued == 2  # the gate and one flush
    assert len(_rows(storage)["analysis_steps"]) == 200
    assert _rows(storage)["analysis_histories"] == [("h", "s-199")]


def test_the_steps_read_back_in_the_order_they_were_recorded(tmp_path):
    rt = RuntimeTracker(_backend(tmp_path), "s")
    for i in range(25):
        rt.trace_step(func=lambda k: k, func_name="note", raw_line=f"note({i})", args=[i], kwargs={}, targets=[])
    rt.storage.settle()

    graph = rt.storage.load_graph(rt._history.history_id)
    steps = sorted(graph["steps"], key=lambda s: s["timestamp"])
    assert [s["raw_line"] for s in steps] == [f"note({i})" for i in range(25)]
    assert all(a["output_state_id"] == b["input_state_id"] for a, b in zip(steps, steps[1:]))
    assert len(graph["states"]) == 26


def _in_stored_order(storage, table: str) -> list:
    con = storage._connect()
    try:
        return [row[0] for row in con.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()]
    finally:
        con.close()


def test_the_steps_of_a_batch_are_stored_in_the_order_they_were_recorded(tmp_path):
    storage = _backend(tmp_path)
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    for i in range(120):
        state, step, _, _, _, delta = _records(i)
        storage.save_state_async(state)
        storage.save_step_async(step, "make", "x = make()", None, "h")
        storage.save_delta_async(delta, step.step_id)
    gate.set()
    storage.settle()

    assert _in_stored_order(storage, "analysis_steps") == [f"step-{i}" for i in range(120)]
    assert _in_stored_order(storage, "analysis_states") == [f"s-{i}" for i in range(120)]
    con = storage._connect()
    try:
        assert [row[0] for row in con.execute("SELECT step_id FROM deltas ORDER BY rowid").fetchall()] == [
            f"step-{i}" for i in range(120)]
    finally:
        con.close()


def test_a_state_saved_again_replaces_its_row(tmp_path):
    storage = _backend(tmp_path)
    state = _records(1)[0]
    storage.save_state_async(state)
    storage.settle()
    state.branch_id = "other"
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    storage.save_state_async(_records(2)[0])
    storage.save_state_async(state)
    gate.set()
    storage.settle()

    assert _rows(storage)["analysis_states"] == [("s-1", "h", "other", "step-1", "s-0"),
                                                 ("s-2", "h", "b", "step-2", "s-1")]
