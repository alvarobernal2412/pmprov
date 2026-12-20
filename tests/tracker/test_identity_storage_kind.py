"""The kind a name keeps its artifact across is how the version is stored, the same live and after resume/checkout."""
import pandas as pd
import pytest

from tracker import DuckDBSQLiteBackend, RuntimeTracker


def _backend(tmp_path):
    return DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(_backend(tmp_path), "s1")


def _make(rt, name, value):
    rt.trace_step(func=lambda: value, func_name=f"make_{name}", raw_line=f"{name} = make_{name}()",
                  args=[], kwargs={}, targets=[name])
    rt.storage.settle()
    return rt._current_state_id


def _pickled_frame(values):
    """An object-column frame: Parquet would change its dtypes, so it is stored as a pickle."""
    return pd.DataFrame({"v": pd.Series(values, dtype=object)})


def _artifact_of(rt, name):
    version = rt._bindings[name]
    return rt.storage.load_artifact_refs([version])[version]["artifact_id"]


def _mime(rt, name):
    version = rt._bindings[name]
    return rt.storage.load_version_mimes([version])[version]


def test_a_pickled_frame_produced_again_after_a_checkout_is_a_new_version_of_the_same_artifact(rt):
    first_state = _make(rt, "p", _pickled_frame([True, False]))
    assert _mime(rt, "p") == "application/x-pmprov-pickle"
    artifact, first_version = _artifact_of(rt, "p"), rt._bindings["p"]
    rt.checkout(first_state)
    _make(rt, "p", _pickled_frame([False, True]))

    assert _artifact_of(rt, "p") == artifact and rt._bindings["p"] != first_version


def test_a_pickled_frame_produced_again_after_a_resume_is_a_new_version_of_the_same_artifact(rt, tmp_path):
    _make(rt, "p", _pickled_frame([True, False]))
    artifact, first_version = _artifact_of(rt, "p"), rt._bindings["p"]
    again = RuntimeTracker.resume(_backend(tmp_path), rt._history.history_id, "s2")
    _make(again, "p", _pickled_frame([False, True]))

    assert _artifact_of(again, "p") == artifact and again._bindings["p"] != first_version


def test_live_and_resumed_sessions_agree_on_the_kind(rt, tmp_path):
    _make(rt, "p", _pickled_frame([True, False]))
    _make(rt, "f", pd.DataFrame({"v": [1]}))
    _make(rt, "n", [1, 2])
    live = {name: rt._artifact_types[_artifact_of(rt, name)] for name in ("p", "f", "n")}
    again = RuntimeTracker.resume(_backend(tmp_path), rt._history.history_id, "s2")
    resumed = {name: again._artifact_types[_artifact_of(again, name)] for name in ("p", "f", "n")}

    assert live == resumed
    assert live["p"] == live["n"] != live["f"]


def test_a_pickled_frame_and_another_pickled_value_under_one_name_share_the_artifact(rt):
    _make(rt, "p", _pickled_frame([True, False]))
    artifact = _artifact_of(rt, "p")
    _make(rt, "p", [1, 2])

    assert _artifact_of(rt, "p") == artifact


def test_a_frame_whose_storage_kind_changes_is_a_new_artifact(rt):
    _make(rt, "p", pd.DataFrame({"v": [1]}))
    artifact = _artifact_of(rt, "p")
    _make(rt, "p", _pickled_frame([True, False]))

    assert _artifact_of(rt, "p") != artifact


def _changed_in_place(rt, df, column_values):
    def change(d):
        d["v"] = column_values
        return d

    rt.trace_step(func=change, func_name="change_df", raw_line="df = change_df(df)", args=[df], kwargs={},
                  targets=["df"])
    rt.storage.settle()


def test_a_frame_changed_in_place_to_another_storage_kind_is_a_new_artifact(rt):
    """As a re-run that flips the kind (above): the kind is the storage kind of the version written."""
    df = pd.DataFrame({"v": [1, 2]})
    rt.trace_step(func=lambda: df, func_name="make_df", raw_line="df = make_df()", args=[], kwargs={}, targets=["df"])
    rt.storage.settle()
    artifact = _artifact_of(rt, "df")
    _changed_in_place(rt, df, pd.Series([True, False], dtype=object))

    assert _mime(rt, "df") == "application/x-pmprov-pickle"
    assert _artifact_of(rt, "df") != artifact


def test_a_frame_changed_in_place_within_its_storage_kind_keeps_its_artifact(rt):
    df = pd.DataFrame({"v": [1, 2]})
    rt.trace_step(func=lambda: df, func_name="make_df", raw_line="df = make_df()", args=[], kwargs={}, targets=["df"])
    rt.storage.settle()
    artifact = _artifact_of(rt, "df")
    _changed_in_place(rt, df, [5, 6])

    assert _mime(rt, "df") == "application/vnd.apache.parquet"
    assert _artifact_of(rt, "df") == artifact
