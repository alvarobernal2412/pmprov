"""Outputs no variable holds: a several-target output has a stable label, a no-target output lives at its own state."""
import pandas as pd
import pytest

from tracker import DuckDBSQLiteBackend, RuntimeTracker


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")


def _settle(rt):
    rt.storage._executor.submit(lambda: None).result()


def _count(rt, table):
    _settle(rt)
    con = rt.storage._connect(read_only=True)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _several(rt, value):
    rt.trace_step(func=lambda: pd.DataFrame({"v": [value]}), func_name="component",
                  raw_line="m.result, m.variants = component()", args=[], kwargs={},
                  targets=["m.result", "m.variants"])
    return rt._current_state_id


def _none(rt, value=1):
    rt.trace_step(func=lambda: pd.DataFrame({"v": [value]}), func_name="agent_step",
                  raw_line="agent.run()", args=[], kwargs={}, targets=[])
    return rt._current_state_id


def _plain(rt, name="a", value=1):
    rt.trace_step(func=lambda: pd.DataFrame({"v": [value]}), func_name=f"make_{name}",
                  raw_line=f"{name} = make()", args=[], kwargs={}, targets=[name])
    return rt._current_state_id


def test_a_several_target_output_is_bound_under_its_targets(rt):
    state = _several(rt, 1)
    _settle(rt)
    assert "m.result, m.variants" in rt.storage.load_state_bindings(state)


def test_a_several_target_step_run_again_is_a_new_version(rt):
    _several(rt, 1)
    first = rt._bindings["m.result, m.variants"]
    _several(rt, 2)
    assert rt._bindings["m.result, m.variants"] != first
    assert _count(rt, "artifacts") == 1


def test_a_no_target_output_is_listed_at_its_own_state(rt):
    own = _none(rt)
    _settle(rt)
    assert len(rt.storage.load_state_artifact_map(own)) == 1
    assert len(rt.storage.load_state_bindings(own)) == 1


def test_a_no_target_output_is_not_listed_in_later_states(rt):
    _none(rt)
    later = _plain(rt, "a")
    _settle(rt)
    assert len(rt.storage.load_state_artifact_map(later)) == 1  # only "a"
    assert set(rt.storage.load_state_bindings(later)) == {"a"}
    assert not rt._tracked.keys() - {"a"}


def test_a_no_target_output_is_not_listed_in_the_next_no_target_state_either(rt):
    _none(rt)
    second = _none(rt, 2)
    _settle(rt)
    assert len(rt.storage.load_state_artifact_map(second)) == 1


def test_a_no_target_output_still_reads_from_its_step(rt):
    own = _none(rt, 7)
    _settle(rt)
    version = rt.storage.load_output_artifact_state_id(own)
    assert version is not None
    assert list(rt.storage.load_artifact(version)["v"]) == [7]


def test_fifty_no_target_steps_do_not_grow_the_mapping(rt):
    for i in range(50):
        last = _none(rt, i)
    _settle(rt)
    assert len(rt.storage.load_state_artifact_map(last)) == 1


def test_named_variables_are_untouched_by_the_rule(rt):
    _plain(rt, "a")
    _none(rt)
    later = _plain(rt, "b")
    _settle(rt)
    assert set(rt.storage.load_state_bindings(later)) == {"a", "b"}
    assert len(rt.storage.load_state_artifact_map(later)) == 2


def _reopen(rt, tmp_path):
    _settle(rt)
    rt.storage.flush() if hasattr(rt.storage, "flush") else None
    backend = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    return RuntimeTracker.resume(backend, rt._history.history_id, "s2")


def test_a_resumed_no_target_state_still_lists_its_label_but_the_next_state_does_not(rt, tmp_path):
    own = _none(rt)
    rt2 = _reopen(rt, tmp_path)
    assert len(rt2._bindings) == 1
    later = _plain(rt2, "a")
    _settle(rt2)
    assert len(rt2.storage.load_state_bindings(own)) == 1
    assert len(rt2.storage.load_state_artifact_map(own)) == 1
    assert set(rt2.storage.load_state_bindings(later)) == {"a"}
    assert len(rt2.storage.load_state_artifact_map(later)) == 1


def test_a_checked_out_no_target_state_still_lists_its_label_but_the_next_state_does_not(rt):
    own = _none(rt)
    _plain(rt, "a")
    _settle(rt)
    rt.checkout(own)
    assert len(rt._bindings) == 1
    later = _plain(rt, "b")
    _settle(rt)
    assert len(rt.storage.load_state_bindings(own)) == 1
    assert set(rt.storage.load_state_bindings(later)) == {"b"}
    assert len(rt.storage.load_state_artifact_map(later)) == 1


def test_fifty_steps_after_a_resume_do_not_keep_the_stale_label(rt, tmp_path):
    _none(rt)
    rt2 = _reopen(rt, tmp_path)
    for i in range(50):
        last = _plain(rt2, "a", i)
    _settle(rt2)
    assert len(rt2.storage.load_state_artifact_map(last)) == 1
    assert set(rt2.storage.load_state_bindings(last)) == {"a"}


def test_a_raise_while_binding_a_no_target_output_does_not_leave_its_label(rt, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(rt, "_refresh_tracked", boom)
    with pytest.raises(RuntimeError):
        _none(rt)
    assert rt._bindings == {} and not rt._tracked and not rt._transient_labels


def test_a_ui_step_right_after_a_resume_does_not_list_the_generated_label(rt, tmp_path):
    own = _none(rt)
    rt2 = _reopen(rt, tmp_path)
    assert len(rt2._bindings) == 1
    ui = rt2.trace_ui_step(widget_type="slider", changed={"k": 1})
    _settle(rt2)
    assert rt2.storage.load_state_bindings(ui) == {}
    assert rt2.storage.load_state_artifact_map(ui) == {}
    assert len(rt2.storage.load_state_bindings(own)) == 1
    assert len(rt2.storage.load_state_artifact_map(own)) == 1
