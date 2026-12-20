"""
A history written by 0.12 keeps reading as before, and new steps recorded on top of it work.

0.12 wrote no state -> version rows. A state held the artifacts its step did not touch as stand-in rows, all of a
step pointing at ONE file, ``<state>.links.ui_alias.json`` = {"links": {artifact_id: content version}}. The helper
below writes that form (as 0.12's ``_link_untouched_artifacts`` and ``_save_artifact_links`` did), on top of
``tests/tracker/old_form.py``, which records the rest of the old form. A fresh backend then resumes it.
"""
import json

import pandas as pd
import pytest

from tests.tracker.old_form import ALIAS, record_like_0_11
from models import ArtifactState
from tracker import DuckDBSQLiteBackend, RuntimeTracker
from tracker import runtime as runtime_module


def _settle(rt):
    rt.storage._executor.submit(lambda: None).result()


def _link_as_0_12(rt, output_state_id, touched):
    """0.12's ``_link_untouched_artifacts``: one links file per step, one stand-in row per untouched artifact."""
    links = {a: v for a, v in rt._artifact_id_to_latest_state.items() if a not in touched}
    if not links:
        return
    path = rt.storage.artifact_dir / f"{output_state_id}.links.ui_alias.json"
    path.write_text(json.dumps({"links": links}), encoding="utf-8")
    checksum_hex, size_bytes = runtime_module._checksum_and_size(str(path))
    for artifact_id in links:
        rt.storage.save_artifact_records_async(None, ArtifactState(
            artifact_state_id=runtime_module._uid(), artifact_id=artifact_id, analysis_state_id=output_state_id,
            mime_type=ALIAS, checksum=f"sha256:{checksum_hex}", content_ref=str(path), size_bytes=size_bytes,
        ), rt._history.history_id)


@pytest.fixture
def old(tmp_path, monkeypatch):
    """A tracker that records like 0.12, on its own backend."""
    rt = record_like_0_11(
        RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1"), monkeypatch)
    monkeypatch.setattr(rt.storage, "save_state_artifacts_async",
                        lambda state_id, mapping: _link_as_0_12(rt, state_id, set(rt._created)))
    return rt


def _resume(old, tmp_path):
    """A new-version tracker on the history *old* wrote."""
    _settle(old)
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    return RuntimeTracker.resume(storage=storage, history_id=old._history.history_id, session_id="s2")


def _frame(rt, name, values):
    rt.trace_step(func=lambda: pd.DataFrame({"v": values}), func_name=f"make_{name}", raw_line=f"{name} = make_{name}()",
                  args=[], kwargs={}, targets=[name])
    return rt._current_state_id


def _plain(rt, i=0):
    rt.trace_step(func=lambda n: None, func_name="note", raw_line=f"note({i})", args=[i], kwargs={}, targets=[])
    return rt._current_state_id


def _none(rt, value):
    rt.trace_step(func=lambda: pd.DataFrame({"v": [value]}), func_name="agent_step", raw_line="agent.run()",
                  args=[], kwargs={}, targets=[])
    return rt._current_state_id


def _held(rt, state_id):
    """artifact id -> (artifact version, name) as the readers list them."""
    return {a["artifact_id"]: (a["artifact_state_id"], a["name"]) for a in rt.storage.load_state_artifacts(state_id)}


def _rows(rt, state_id):
    """The state's own artifact_states rows as stored: [(artifact_id, artifact_state_id, mime_type)]."""
    con = rt.storage._connect(read_only=True)
    try:
        return sorted(con.execute("SELECT artifact_id, artifact_state_id, mime_type FROM artifact_states "
                                  "WHERE analysis_state_id = ?", [state_id]).fetchall())
    finally:
        con.close()


def _old_history(old):
    """a, b, c recorded, then two plain steps. Returns (states, content version of each artifact)."""
    sa = _frame(old, "a", [1, 2])
    sb = _frame(old, "b", [3, 4, 5])
    sc = _frame(old, "c", [6])
    p1 = _plain(old, 1)
    p2 = _plain(old, 2)
    _settle(old)
    contents = {a: v for a, v in old._artifact_id_to_latest_state.items()}
    return [sa, sb, sc, p1, p2], contents


def test_an_old_state_reads_as_before_and_a_new_one_from_its_mapping(old, tmp_path):
    states, contents = _old_history(old)
    last_old = states[-1]
    stand_ins = _rows(old, last_old)
    # the 0.12 form as written: three stand-ins, one links file, no mapping rows
    assert len(stand_ins) == 3 and all(m == ALIAS for _a, _v, m in stand_ins)
    links_file = tmp_path / "a" / f"{last_old}.links.ui_alias.json"
    assert set(json.loads(links_file.read_text())["links"]) == set(contents)
    assert old.storage.load_state_artifact_map(last_old) == {}

    rt = _resume(old, tmp_path)
    # as before: the readers list the stand-ins, and each one loads the real content
    assert {a: v for a, v, _m in stand_ins} == {a: v for a, (v, _n) in _held(rt, last_old).items()}
    expected = {contents[a]: list(rt.storage.load_artifact(contents[a])["v"]) for a in contents}
    for artifact_id, version, _m in stand_ins:
        assert version != contents[artifact_id]
        assert list(rt.storage.load_artifact(version)["v"]) == expected[contents[artifact_id]]
    assert {n for _v, n in _held(rt, last_old).values()} == {"a", "b", "c"}

    new = _plain(rt, 3)
    _settle(rt)
    # the new state lists the real versions, from its mapping
    assert rt.storage.load_state_artifact_map(new) == contents
    assert {a: v for a, (v, _n) in _held(rt, new).items()} == contents
    # the old state is unchanged by it
    assert {a: v for a, v, _m in stand_ins} == {a: v for a, (v, _n) in _held(rt, last_old).items()}
    assert _rows(rt, last_old) == stand_ins


def test_a_name_produced_again_after_resuming_an_old_history_keeps_its_artifact(old, tmp_path):
    states, contents = _old_history(old)
    before = _held(old, states[-1])
    rt = _resume(old, tmp_path)
    artifact_a = next(a for a, (_v, n) in before.items() if n == "a")

    new = _frame(rt, "a", [7, 8, 9])
    _settle(rt)

    mapping = rt.storage.load_state_artifact_map(new)
    assert set(mapping) == set(contents)  # no fourth artifact
    assert mapping[artifact_a] != contents[artifact_a]
    assert list(rt.storage.load_artifact(mapping[artifact_a])["v"]) == [7, 8, 9]
    assert {k: v for k, v in mapping.items() if k != artifact_a} == {k: v for k, v in contents.items() if k != artifact_a}
    con = rt.storage._connect(read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 3
    finally:
        con.close()
    assert _held(rt, states[-1]) == before  # the old state still lists a as it was
    assert list(rt.storage.load_artifact(before[artifact_a][0])["v"]) == [1, 2]


def test_restore_of_an_old_state_after_new_steps_is_unchanged(old, tmp_path):
    states, _contents = _old_history(old)
    old_restore = {s: {k: v.copy() for k, v in old.restore_state(s).variables.items()} for s in states}
    rt = _resume(old, tmp_path)
    _frame(rt, "a", [7, 8, 9])
    _frame(rt, "d", [0])
    _plain(rt, 5)
    _settle(rt)

    for s in states:
        restored = rt.restore_state(s).variables
        assert set(restored) == set(old_restore[s])
        for name, value in old_restore[s].items():
            pd.testing.assert_frame_equal(restored[name], value)
    assert list(old_restore[states[-1]]["a"]["v"]) == [1, 2]


def test_lifecycle_spans_old_and_new_versions_of_a_name(old, tmp_path):
    states, _contents = _old_history(old)
    rt = _resume(old, tmp_path)
    newer = _frame(rt, "a", [7, 8, 9])
    latest = _frame(rt, "a", [7, 8, 9, 10])
    _settle(rt)

    chain = rt.storage.load_artifact_lifecycle(latest)
    assert [c["state_id"] for c in chain] == [states[0], newer, latest]
    assert [c["raw_line"] for c in chain] == ["a = make_a()"] * 3
    # an old state sees the same artifact, and a name the new steps never touched keeps its single version
    assert [c["state_id"] for c in rt.storage.load_artifact_lifecycle(states[0])][0] == states[0]
    assert [c["state_id"] for c in rt.storage.load_artifact_lifecycle(states[1])] == [states[1]]


def test_a_generated_label_bound_in_old_states_stays_there_and_is_not_carried_on(old, tmp_path):
    _frame(old, "a", [1])
    own = _none(old, 5)
    later = [_plain(old, 1), _plain(old, 2)]
    _settle(old)
    old_states = [own, *later]
    artifact_id = next(a for a, (_v, n) in _held(old, own).items() if n != "a")
    label = f"dataframe_{artifact_id[:8]}"
    version = old.storage.load_state_bindings(own)[label]
    for s in later:  # 0.12 carried the label on to every later state; today's tracker drops it, so write it by hand
        old.storage.save_state_bindings_async(s, {**old.storage.load_state_bindings(s), label: version})
    _settle(old)
    bindings = {s: old.storage.load_state_bindings(s) for s in old_states}
    assert all(label in b for b in bindings.values()), bindings  # bound across several old states
    listed = {s: _held(old, s) for s in old_states}

    rt = _resume(old, tmp_path)
    new = _plain(rt, 3)
    _settle(rt)

    for s in old_states:
        assert rt.storage.load_state_bindings(s) == bindings[s]
        assert _held(rt, s) == listed[s]
    assert label not in rt.storage.load_state_bindings(new)
    assert artifact_id not in rt.storage.load_state_artifact_map(new)
    assert artifact_id not in _held(rt, new)


def test_the_curated_history_copy_works_on_a_mixed_history(old, tmp_path):
    states, contents = _old_history(old)
    rt = _resume(old, tmp_path)
    _frame(rt, "a", [7, 8, 9])
    new = _plain(rt, 3)
    _settle(rt)

    chain = rt.storage.load_ancestor_chain(new)
    step_ids = [c["step_id"] for c in chain]
    copy_id = rt.storage.materialize_curated_history(step_ids, name="mixed")

    graph = rt.storage.load_graph(copy_id)
    copied = [s["state_id"] for s in sorted(graph["states"], key=lambda s: s["timestamp"]) if s["produced_by_step_id"]]
    assert len(copied) == len(step_ids)
    for state_id in copied:
        for a in rt.storage.load_state_artifacts(state_id):
            assert rt.storage.load_artifact(a["artifact_state_id"]) is not None
    # the copy of the new-form plain step lists what the original lists
    original = {a["name"] for a in rt.storage.load_state_artifacts(new)}
    assert {a["name"] for a in rt.storage.load_state_artifacts(copied[-1])} == original
    # one artifact per name in the copy: the new steps' mapping reuses the copies the old steps made
    con = rt.storage._connect(read_only=True)
    try:
        names = sorted(r[0] for r in con.execute("SELECT name FROM artifacts WHERE history_id = ?", [copy_id]).fetchall())
    finally:
        con.close()
    assert names == ["a", "b", "c"]


def _mixed_chain(old, tmp_path):
    """Old a, b, an old plain step P (0.12 links form), then a resumed new plain step N. Returns (rt, N)."""
    _frame(old, "a", [1, 2])
    _frame(old, "b", [3, 4, 5])
    p = _plain(old, 1)
    rt = _resume(old, tmp_path)
    n = _plain(rt, 2)
    _settle(rt)
    return rt, p, n


def _copy_of(rt, n):
    copy_id = rt.create_independent_history_from_state(n, name="mixed-chain")
    graph = rt.storage.load_graph(copy_id)
    states = [s["state_id"] for s in sorted(graph["states"], key=lambda s: s["timestamp"])]
    return copy_id, states[0], states[1:]


def test_the_curated_copy_of_a_mixed_chain_has_one_artifact_per_source_artifact(old, tmp_path):
    rt, _p, n = _mixed_chain(old, tmp_path)
    copy_id, _root, _copied = _copy_of(rt, n)

    con = rt.storage._connect(read_only=True)
    try:
        names = sorted(r[0] for r in con.execute("SELECT name FROM artifacts WHERE history_id = ?", [copy_id]).fetchall())
    finally:
        con.close()
    assert names == ["a", "b"]


def test_the_copied_stand_ins_of_an_old_links_form_step_resolve_to_their_content(old, tmp_path):
    """Known 0.12 defect of the curated copy (a stand-in copied under a new artifact id found no entry in the links file)."""
    rt, _p, n = _mixed_chain(old, tmp_path)
    _copy_id, _root, copied = _copy_of(rt, n)

    for state_id in copied:
        listed = {a["name"]: rt.storage.load_artifact(a["artifact_state_id"]) for a in rt.storage.load_state_artifacts(state_id)}
        assert set(listed) == {"a", "b"}, state_id
        assert list(listed["a"]["v"]) == [1, 2] and list(listed["b"]["v"]) == [3, 4, 5]


def test_the_root_of_a_clone_holds_the_versions_created_before_its_chain(old, tmp_path):
    """The chain starts at b's step, so a (created earlier) has its version at the clone's root: pinned here."""
    rt, _p, n = _mixed_chain(old, tmp_path)
    _copy_id, root, copied = _copy_of(rt, n)

    held = rt.storage.load_state_artifacts(root)
    assert [a["name"] for a in held] == ["a"]
    assert held[0]["origin_raw_line"] is None
    assert list(rt.storage.load_artifact(held[0]["artifact_state_id"])["v"]) == [1, 2]
    assert rt.storage.load_output_artifact_state_id(root) == held[0]["artifact_state_id"]
    chain = rt.storage.load_artifact_lifecycle(root)
    assert [c["state_id"] for c in chain] == [root] and chain[0]["raw_line"] is None
    # the first copied step has its own artifact (b); the root's version is not taken for it
    assert rt.storage.load_output_artifact_state_id(copied[0]) != held[0]["artifact_state_id"]


def _listed_content(rt, state_id):
    return {a["name"]: list(rt.storage.load_artifact(a["artifact_state_id"])["v"])
            for a in rt.storage.load_state_artifacts(state_id)}


@pytest.mark.parametrize("form", ["0.11", "0.12"])
def test_the_curated_copy_of_a_purely_old_form_history(form, tmp_path, monkeypatch, request):
    """No step of the history has mapping rows: the copy reads every state from its stand-ins."""
    if form == "0.12":
        old = request.getfixturevalue("old")
    else:
        old = record_like_0_11(RuntimeTracker(
            DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1"), monkeypatch)
    states, _contents = _old_history(old)
    assert all(old.storage.load_state_artifact_map(s) == {} for s in states)

    _copy_id, root, copied = _copy_of(old, states[-1])

    assert len(copied) == 3  # the chain starts at the last step with an artifact of its own (c's)
    assert _listed_content(old, root) == {"a": [1, 2], "b": [3, 4, 5]}
    for state_id in copied:
        assert _listed_content(old, state_id) == {"a": [1, 2], "b": [3, 4, 5], "c": [6]}
    assert all(old.storage.load_state_artifact_map(s) for s in copied)  # the copy is in the new form


def test_the_curated_copy_leaves_out_a_dangling_stand_in(old, tmp_path):
    """A stand-in whose target is gone holds no content: the copied state does not list it."""
    states, contents = _old_history(old)
    last = states[-1]
    links_file = tmp_path / "a" / f"{last}.links.ui_alias.json"
    links = json.loads(links_file.read_text())
    c = next(a for a, v in contents.items() if list(old.storage.load_artifact(v)["v"]) == [6])
    links["links"][c] = "gone"
    links_file.write_text(json.dumps(links), encoding="utf-8")

    _copy_id, _root, copied = _copy_of(old, last)

    assert _listed_content(old, copied[-1]) == {"a": [1, 2], "b": [3, 4, 5]}
    assert _listed_content(old, copied[-2]) == {"a": [1, 2], "b": [3, 4, 5], "c": [6]}
