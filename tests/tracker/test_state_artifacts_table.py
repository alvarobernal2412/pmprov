"""The table that maps an analysis state to the version of each artifact it holds, and its storage API."""
import pandas as pd
import pytest

from tracker import DuckDBSQLiteBackend, RuntimeTracker
from tracker.runtime import _infer_artifact_type
from tracker.storage import _commit


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")


def _save(rt, state_id, mapping):
    rt.storage.save_state_artifacts_async(state_id, mapping)
    rt.storage.settle()


def test_a_mapping_is_read_back_as_written(rt):
    _save(rt, "s1", {"a1": "v1", "a2": "v2"})

    assert rt.storage.load_state_artifact_map("s1") == {"a1": "v1", "a2": "v2"}


def test_a_state_without_mapping_reads_as_empty(rt):
    assert rt.storage.load_state_artifact_map("nope") == {}


def test_writing_a_state_again_replaces_its_rows(rt):
    _save(rt, "s1", {"a1": "v1"})
    _save(rt, "s1", {"a1": "v9"})

    assert rt.storage.load_state_artifact_map("s1") == {"a1": "v9"}


def test_an_empty_mapping_stores_nothing(rt):
    _save(rt, "s1", {})

    assert rt.storage.load_state_artifact_map("s1") == {}


def test_the_mapping_of_one_state_does_not_show_in_another(rt):
    _save(rt, "s1", {"a1": "v1"})
    _save(rt, "s2", {"a1": "v2"})

    assert rt.storage.load_state_artifact_map("s1") == {"a1": "v1"}


def test_a_batch_of_many_rows_is_stored(rt):
    _save(rt, "s1", {f"a{i}": f"v{i}" for i in range(100)})

    assert len(rt.storage.load_state_artifact_map("s1")) == 100


def _stand_in_of(rt, state_id):
    """The stand-in version a UI step stored for itself."""
    con = rt.storage._connect(read_only=True)
    try:
        return con.execute("SELECT artifact_state_id FROM artifact_states WHERE analysis_state_id = ?",
                           [state_id]).fetchone()[0]
    finally:
        con.close()


def test_refs_give_artifact_type_and_the_real_version(rt):
    frame = pd.DataFrame({"v": [1]})
    rt.trace_step(func=lambda: frame, func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    first = rt._current_state_id
    rt.storage.settle()
    (real,) = rt.storage.load_state_artifacts(first)
    rt.trace_ui_step(widget_type="slider", changed={"v": 1}, df=frame)
    rt.storage.settle()
    standin = {"artifact_state_id": _stand_in_of(rt, rt._current_state_id)}
    real_id, art = real["artifact_state_id"], real["artifact_id"]

    refs = rt.storage.load_artifact_refs([real_id, standin["artifact_state_id"], "missing"])

    frame_type = _infer_artifact_type(pd.DataFrame({"v": [1]})).value
    assert refs[real_id] == {"artifact_id": art, "artifact_type": frame_type, "real_artifact_state_id": real_id}
    assert refs[standin["artifact_state_id"]]["real_artifact_state_id"] == real_id
    assert "missing" not in refs


def test_a_database_of_the_old_form_gets_the_table_when_opened(tmp_path):
    first = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    con = first._connect()
    try:
        con.execute("DROP TABLE state_artifacts")
        _commit(con)
    finally:
        con.close()
    del first

    reopened = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")

    assert reopened.load_state_artifact_map("s1") == {}


def test_refs_of_real_single_target_stand_in_and_missing_use_one_connection(rt, monkeypatch):
    frame = pd.DataFrame({"v": [1]})
    rt.trace_step(func=lambda: frame, func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    rt.storage.settle()
    (real,) = rt.storage.load_state_artifacts(rt._current_state_id)
    rt.trace_ui_step(widget_type="slider", changed={"v": 1}, df=frame)
    rt.storage.settle()
    standin = _stand_in_of(rt, rt._current_state_id)
    calls = []
    original = rt.storage._connect
    monkeypatch.setattr(rt.storage, "_connect", lambda *a, **k: calls.append(1) or original(*a, **k))

    refs = rt.storage.load_artifact_refs([real["artifact_state_id"], standin, "missing"])

    assert refs[standin]["real_artifact_state_id"] == real["artifact_state_id"] and len(calls) == 1


def _ui_stand_in(rt):
    """a, then a UI step on it: (real version of a, the UI step's stand-in, its alias file)."""
    frame = pd.DataFrame({"v": [1]})
    rt.trace_step(func=lambda: frame, func_name="make_a", raw_line="a = make_a()", args=[], kwargs={}, targets=["a"])
    rt.storage.settle()
    (real,) = rt.storage.load_state_artifacts(rt._current_state_id)
    rt.trace_ui_step(widget_type="slider", changed={"v": 1}, df=frame)
    rt.storage.settle()
    standin = _stand_in_of(rt, rt._current_state_id)
    return real["artifact_state_id"], standin, rt.storage.load_artifact_path(standin)


def _delete_version(rt, version):
    con = rt.storage._connect()
    try:
        con.execute("DELETE FROM artifact_states WHERE artifact_state_id = ?", [version])
        _commit(con)
    finally:
        con.close()


def test_a_stand_in_whose_version_is_gone_is_not_reported_as_a_real_version(rt):
    real, standin, _path = _ui_stand_in(rt)
    _delete_version(rt, real)

    assert standin not in rt.storage.load_artifact_refs([standin])
    assert rt.storage.load_artifact(standin) is None


def test_a_stand_in_never_resolves_to_another_artifacts_version(rt):
    """A single-target file naming another artifact (an overwritten pre-0.12 link) and no content of its own."""
    real, standin, path = _ui_stand_in(rt)
    rt.trace_step(func=lambda: pd.DataFrame({"w": [9]}), func_name="make_b", raw_line="b = make_b()",
                  args=[], kwargs={}, targets=["b"])
    rt.storage.settle()
    other = rt._bindings["b"]
    with open(path, "w", encoding="utf-8") as f:
        f.write('{"parent_artifact_state_id": "%s"}' % other)
    _delete_version(rt, real)

    assert standin not in rt.storage.load_artifact_refs([standin])
    assert rt.storage.load_artifact(standin) is None
