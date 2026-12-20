"""A variable name keeps its artifact: producing the name again is a new version of the same artifact."""
import pandas as pd
import pytest

from tests.tracker.test_course_patterns import Notebook
from tracker import DuckDBSQLiteBackend, RuntimeTracker


def _backend(tmp_path):
    return DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(_backend(tmp_path), "s1")


def _settle(rt):
    rt.storage._executor.submit(lambda: None).result()


def _make(rt, name, value):
    rt.trace_step(func=lambda: value, func_name=f"make_{name}", raw_line=f"{name} = make_{name}()",
                  args=[], kwargs={}, targets=[name])
    return rt._current_state_id


def _frame(rt, name, values):
    return _make(rt, name, pd.DataFrame({"v": values}))


def _count(rt, table):
    _settle(rt)
    con = rt.storage._connect(read_only=True)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _version(rt, name):
    return rt._bindings[name]


def _artifact_of(rt, name):
    _settle(rt)
    version = rt._bindings[name]
    return rt.storage.load_artifact_refs([version])[version]["artifact_id"]


def test_a_name_produced_again_is_a_new_version_of_the_same_artifact(rt):
    _frame(rt, "a", [1])
    first, first_version = _artifact_of(rt, "a"), _version(rt, "a")
    _frame(rt, "a", [2])

    assert _artifact_of(rt, "a") == first and _version(rt, "a") != first_version
    assert _count(rt, "artifacts") == 1


def test_eighty_runs_of_three_names_keep_three_artifacts(rt):
    for i in range(80):
        for name in "abc":
            last = _frame(rt, name, [i])

    assert _count(rt, "artifacts") == 3
    assert len(rt.storage.load_state_artifact_map(last)) == 3


def test_a_change_in_place_stays_the_same_artifact(rt):
    frame = pd.DataFrame({"v": [1]})
    _make(rt, "a", frame)
    first = _artifact_of(rt, "a")

    def change():
        frame["w"] = 1
        return frame

    rt.trace_step(func=change, func_name="change", raw_line="a['w'] = 1", args=[], kwargs={}, targets=["a"])

    assert _artifact_of(rt, "a") == first and _count(rt, "artifacts") == 1


def test_a_shared_artifact_is_not_taken_over(tmp_path, monkeypatch):
    nb = Notebook(tmp_path, monkeypatch)
    nb.run("a = pd.DataFrame({'v': [1]})")
    nb.run("b = a")
    nb.run("a = pd.DataFrame({'v': [2]})")
    rt = nb.rt
    nb.state()

    assert _artifact_of(rt, "a") != _artifact_of(rt, "b")
    assert _count(rt, "artifacts") == 2
    mapping = rt.storage.load_state_artifact_map(rt._current_state_id)
    assert len(mapping) == 2 and mapping[_artifact_of(rt, "b")] == _version(rt, "b")


def test_a_name_that_changes_type_is_a_new_artifact(rt):
    _frame(rt, "a", [1])
    first = _artifact_of(rt, "a")
    _make(rt, "a", [1, 2])

    assert _artifact_of(rt, "a") != first
    assert _count(rt, "artifacts") == 2


def test_a_pickled_value_produced_again_keeps_its_artifact(rt):
    _make(rt, "a", [1, 2])
    first = _artifact_of(rt, "a")
    _make(rt, "a", [3])

    assert _artifact_of(rt, "a") == first and _count(rt, "artifacts") == 1


def test_a_new_artifact_is_named_after_its_variable(rt):
    _frame(rt, "a", [1])
    _make(rt, "p", [1])
    _settle(rt)
    con = rt.storage._connect(read_only=True)
    try:
        names = {r[0] for r in con.execute("SELECT name FROM artifacts").fetchall()}
    finally:
        con.close()

    assert names == {"a", "p"}


def test_a_name_unbound_and_bound_again_is_a_new_artifact(rt):
    _frame(rt, "a", [1])
    first = _artifact_of(rt, "a")
    _make(rt, "a", None)
    assert "a" not in rt._bindings
    _frame(rt, "a", [2])

    assert _artifact_of(rt, "a") != first
    assert _count(rt, "artifacts") == 2


def test_a_tuple_step_run_twice_keeps_both_artifacts(rt):
    for i in range(2):
        rt.trace_step(func=lambda: (pd.DataFrame({"v": [i]}), pd.DataFrame({"v": [i, i]})), func_name="pair",
                      raw_line="a, b = pair()", args=[], kwargs={}, targets=["a", "b"])
    last = rt._current_state_id

    assert _count(rt, "artifacts") == 2
    assert len(rt.storage.load_state_artifact_map(last)) == 2


def test_identity_continues_after_resume(tmp_path):
    first = RuntimeTracker(_backend(tmp_path), "s1")
    _frame(first, "a", [1])
    artifact = _artifact_of(first, "a")
    history_id = first._history.history_id

    again = RuntimeTracker.resume(_backend(tmp_path), history_id, "s2")
    _frame(again, "a", [2])

    assert _artifact_of(again, "a") == artifact and _count(again, "artifacts") == 1


def test_identity_continues_after_resume_for_a_pickled_value(tmp_path):
    first = RuntimeTracker(_backend(tmp_path), "s1")
    _make(first, "a", [1])
    artifact = _artifact_of(first, "a")
    again = RuntimeTracker.resume(_backend(tmp_path), first._history.history_id, "s2")
    _make(again, "a", [2])
    _frame(again, "b", [1])
    _make(again, "b", [2])

    assert _artifact_of(again, "a") == artifact and _count(again, "artifacts") == 3


def test_identity_follows_a_checkout(rt):
    v1_state = _frame(rt, "a", [1])
    artifact = _artifact_of(rt, "a")
    _frame(rt, "a", [2])
    rt.checkout(v1_state)
    _frame(rt, "a", [3])

    assert _artifact_of(rt, "a") == artifact and _count(rt, "artifacts") == 1
    assert _count(rt, "artifact_states") == 3


def test_a_second_history_in_the_same_database_has_its_own_artifacts(tmp_path):
    one = RuntimeTracker(_backend(tmp_path), "s1")
    _frame(one, "a", [1])
    two = RuntimeTracker(_backend(tmp_path), "s2")
    _frame(two, "a", [1])

    assert _artifact_of(one, "a") != _artifact_of(two, "a")
    assert _count(two, "artifacts") == 2


def test_lifecycle_of_a_name_lists_its_versions_in_order(rt):
    for i in range(3):
        last = _frame(rt, "a", [i])
    _settle(rt)

    assert len(rt.storage.load_artifact_lifecycle(last)) == 3


def _set_column(frame):
    frame["c"] = 1
    return frame


def test_a_change_in_place_after_a_rerun_stays_the_same_artifact(rt):
    _frame(rt, "a", [1])
    frame = pd.DataFrame({"v": [2]})
    _make(rt, "a", frame)  # produced again: takes its artifact by name
    first = _artifact_of(rt, "a")

    rt.trace_step(func=_set_column, func_name="set_column", raw_line="a['c'] = 1", args=[frame], kwargs={},
                  targets=["a"])

    assert _artifact_of(rt, "a") == first and _count(rt, "artifacts") == 1


def test_an_alias_after_a_rerun_then_a_change_through_it_keeps_one_artifact(rt):
    from tracker.step_ops import alias

    _frame(rt, "a", [1])
    frame = pd.DataFrame({"v": [2]})
    _make(rt, "a", frame)  # produced again: takes its artifact by name
    first = _artifact_of(rt, "a")
    rt.trace_step(func=alias, func_name="alias", raw_line="b = a", args=[frame], kwargs={}, targets=["b"])
    rt.trace_step(func=_set_column, func_name="set_column", raw_line="b['c'] = 1", args=[frame], kwargs={},
                  targets=["b"])

    assert _artifact_of(rt, "a") == first and _artifact_of(rt, "b") == first
    assert _count(rt, "artifacts") == 1


def test_a_collected_objects_registry_entry_is_not_used_for_a_new_object_at_its_address(rt):
    _frame(rt, "y", [0])
    mine = _artifact_of(rt, "y")
    _frame(rt, "x", [1])
    dead_xs = _artifact_of(rt, "x")
    frame = pd.DataFrame({"v": [2]})
    # x's frame was collected and *frame* landed on its address: its entry is still there, its reference dead.
    rt._artifact_registry[id(frame)] = dead_xs
    rt._registered_refs[id(frame)] = lambda: None
    _make(rt, "y", frame)  # produced again: takes y's artifact by name
    assert _artifact_of(rt, "y") == mine

    rt.trace_step(func=_set_column, func_name="set_column", raw_line="y['c'] = 1", args=[frame], kwargs={},
                  targets=["y"])

    assert _artifact_of(rt, "y") == mine
