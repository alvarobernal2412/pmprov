"""Every state maps each artifact it holds to the version it holds: no stand-in rows, no link files.

An artifact a step did not touch keeps its version id from state to state.
"""
import logging

import pandas as pd
import pytest

from tests.tracker.test_course_patterns import Notebook
from tracker import DuckDBSQLiteBackend, RuntimeTracker

ALIAS = "application/x-pmprov-ui-alias+json"


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")


def _settle(rt):
    rt.storage._executor.submit(lambda: None).result()


def _frame(rt, name, values):
    rt.trace_step(func=lambda: pd.DataFrame({"v": values}), func_name=f"make_{name}", raw_line=f"{name} = make_{name}()",
                  args=[], kwargs={}, targets=[name])
    return rt._current_state_id


def _plain(rt, i=0):
    rt.trace_step(func=lambda n: None, func_name="note", raw_line=f"note({i})", args=[i], kwargs={}, targets=[])
    return rt._current_state_id


def _mapping(rt, state_id):
    _settle(rt)
    return rt.storage.load_state_artifact_map(state_id)


def _values(rt, state_id):
    """The frames a state maps, in the order the artifacts were created."""
    mapping = _mapping(rt, state_id)
    return sorted(([list(rt.storage.load_artifact(v)["v"]) for v in mapping.values()]), key=lambda x: (len(x), x))


def _count(rt, where):
    _settle(rt)
    con = rt.storage._connect(read_only=True)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {where}").fetchone()[0]
    finally:
        con.close()


def _artifact_of(rt, name):
    _settle(rt)
    return rt.storage.load_artifact_refs([rt._bindings[name]])[rt._bindings[name]]["artifact_id"]


def test_a_state_lists_every_bound_artifact_with_its_version(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3, 4, 5])
    _frame(rt, "c", [6])
    later = _plain(rt)

    assert _values(rt, later) == [[6], [1, 2], [3, 4, 5]]
    assert len(_mapping(rt, later)) == 3


def test_an_untouched_artifact_adds_no_artifact_state(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3])
    before = _count(rt, "artifact_states")
    for i in range(30):
        _plain(rt, i)

    assert _count(rt, "artifact_states") == before


def test_an_untouched_artifact_keeps_its_version_id(rt):
    first = _frame(rt, "a", [1, 2])
    art_a = _artifact_of(rt, "a")
    _frame(rt, "b", [3])
    later = _plain(rt)

    assert _mapping(rt, later)[art_a] == _mapping(rt, first)[art_a]


def test_a_step_writes_no_link_file(rt, tmp_path):
    _frame(rt, "a", [1])
    _frame(rt, "b", [2])
    for i in range(3):
        _plain(rt, i)
    _settle(rt)

    assert not [f for f in (tmp_path / "a").iterdir() if f.name.endswith(".links.ui_alias.json")]


def test_no_stand_in_rows_for_untouched_artifacts(rt):
    _frame(rt, "a", [1])
    _frame(rt, "b", [2])
    for i in range(5):
        _plain(rt, i)

    assert _count(rt, f"artifact_states WHERE mime_type = '{ALIAS}'") == 0


def test_a_ui_step_maps_the_real_version_not_its_alias(rt):
    first = _frame(rt, "a", [1, 2])
    art_a = _artifact_of(rt, "a")
    real = _mapping(rt, first)[art_a]
    ui = rt.trace_ui_step(widget_type="slider", changed={"x": 1}, df=rt._tracked["a"][0]())

    assert _mapping(rt, ui)[art_a] == real
    assert _mapping(rt, _plain(rt))[art_a] == real


def test_an_input_frame_stored_on_first_sight_is_listed_in_that_state_only(rt):
    frame = pd.DataFrame({"v": [9, 9]})
    rt.trace_step(func=lambda d: None, func_name="count_rows", raw_line="count_rows(frame)",
                  args=[frame], kwargs={}, targets=[])
    state = rt._current_state_id
    later = _plain(rt)
    _settle(rt)

    assert [list(rt.storage.load_artifact(v)["v"]) for v in _mapping(rt, state).values()] == [[9, 9]]
    assert _mapping(rt, later) == {}


def test_the_mapping_survives_resume(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    first = RuntimeTracker(storage, "s1")
    _frame(first, "a", [1])
    _frame(first, "b", [2, 3])
    _settle(first)
    history_id = first._history.history_id

    again = RuntimeTracker.resume(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), history_id, "s2")
    later = _plain(again)

    assert _values(again, later) == [[1], [2, 3]]


def test_restore_gives_the_same_variables_as_before(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3, 4, 5])
    _frame(rt, "c", [6])
    later = _plain(rt)
    _settle(rt)

    restored = rt.restore_state(later).variables
    assert {n: list(restored[n]["v"]) for n in "abc"} == {"a": [1, 2], "b": [3, 4, 5], "c": [6]}


# ---- through the notebook's own statements ------------------------------------

@pytest.fixture
def nb(tmp_path, monkeypatch):
    return Notebook(tmp_path, monkeypatch)


def test_a_name_bound_to_a_ui_alias_maps_the_real_version_in_a_notebook(nb):
    nb.run("a = pd.DataFrame({'v': [1, 2]})")
    rt = nb.rt
    art_a = _artifact_of(rt, "a")
    real = _mapping(rt, nb.state())[art_a]
    rt.trace_ui_step(widget_type="slider", changed={"x": 1}, df=nb.ns["a"])
    nb.run("b = a")
    mapping = _mapping(rt, nb.state())

    assert mapping[art_a] == real
    assert _count(rt, f"artifact_states WHERE mime_type = '{ALIAS}' AND artifact_state_id IN "
                      f"(SELECT artifact_state_id FROM state_artifacts WHERE state_id = '{nb.state()}')") == 0


def test_a_version_created_through_another_name_is_listed(nb):
    nb.run("df = pd.DataFrame({'a': [1, 2]})")
    nb.run("df2 = df")
    rt = nb.rt
    art = _artifact_of(rt, "df")
    before = _mapping(rt, nb.state())[art]
    nb.run("df2['c'] = 1")
    after = _mapping(rt, nb.state())[art]

    assert after != before
    assert after == rt._real_version.get(rt._bindings["df"], rt._bindings["df"])


def _resumed_without_refs(rt, tmp_path, monkeypatch):
    """A resume whose artifact lookups failed (logged only): the bindings come back without their artifacts."""
    _settle(rt)
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    real = storage.load_artifact_refs

    def broken(ids):
        raise RuntimeError("the database is busy")

    monkeypatch.setattr(storage, "load_artifact_refs", broken)
    again = RuntimeTracker.resume(storage=storage, history_id=rt._history.history_id, session_id="s2")
    monkeypatch.setattr(storage, "load_artifact_refs", real)
    return again


def test_a_binding_whose_artifact_was_not_loaded_is_still_mapped(rt, tmp_path, monkeypatch):
    _frame(rt, "a", [1, 2])
    artifact = _artifact_of(rt, "a")
    again = _resumed_without_refs(rt, tmp_path, monkeypatch)
    assert again._artifact_of == {}

    state = _plain(again)

    assert artifact in _mapping(again, state)


def test_a_binding_that_cannot_be_mapped_is_warned_about_once(rt, tmp_path, monkeypatch, caplog):
    _frame(rt, "a", [1, 2])
    _settle(rt)
    rt._bindings["ghost"] = "no-such-version"
    with caplog.at_level(logging.WARNING, logger="pmprov"):
        _plain(rt, 1)
        _plain(rt, 2)

    warned = [r.getMessage() for r in caplog.records if "ghost" in r.getMessage()]
    assert len(warned) == 1


def test_a_name_whose_artifact_was_recovered_keeps_it_when_rebound(rt, tmp_path, monkeypatch):
    _frame(rt, "a", [1, 2])
    artifact = _artifact_of(rt, "a")
    again = _resumed_without_refs(rt, tmp_path, monkeypatch)
    _plain(again)  # the lookup recovers a's artifact

    _frame(again, "a", [3])

    assert _artifact_of(again, "a") == artifact


def test_a_lookup_that_raises_is_not_repeated_at_every_step(rt, tmp_path, monkeypatch):
    _frame(rt, "a", [1, 2])
    again = _resumed_without_refs(rt, tmp_path, monkeypatch)
    calls = []

    def broken(ids):
        calls.append(ids)
        raise RuntimeError("the database is busy")

    monkeypatch.setattr(again.storage, "load_artifact_refs", broken)
    _plain(again, 1)
    _plain(again, 2)

    assert len(calls) == 1
