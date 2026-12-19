"""Every state lists every artifact known so far: the ones its step did not touch are linked forward (aliases).

One step links all of them with one file, and each link reads back as its own artifact.
"""
import pandas as pd
import pytest

from tracker import DuckDBSQLiteBackend, RuntimeTracker
from tracker import runtime as runtime_module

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


def _linked(rt, state_id):
    """The artifact states a state lists, oldest artifact first."""
    return [a["artifact_state_id"] for a in rt.storage.load_state_artifacts(state_id)]


def _values(rt, state_id):
    return [list(rt.storage.load_artifact(link)["v"]) for link in _linked(rt, state_id)]


def test_each_linked_artifact_reads_back_as_itself(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3, 4, 5])
    _frame(rt, "c", [6])
    later = _plain(rt)
    _settle(rt)

    assert _values(rt, later) == [[1, 2], [3, 4, 5], [6]]


def test_a_link_reads_back_after_many_steps(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3])
    for i in range(30):
        last = _plain(rt, i)
    _settle(rt)

    assert _values(rt, last) == [[1, 2], [3]]


def test_one_step_writes_one_link_file(rt, tmp_path, monkeypatch):
    for i, name in enumerate("abcdef"):
        _frame(rt, name, [i])
    saves, sums = [], []
    save, checksum = rt.storage.save_artifact, runtime_module._checksum_and_size
    monkeypatch.setattr(rt.storage, "save_artifact", lambda *a, **k: saves.append(k.get("kind")) or save(*a, **k))
    monkeypatch.setattr(runtime_module, "_checksum_and_size", lambda path: sums.append(path) or checksum(path))

    later = _plain(rt)
    _settle(rt)

    assert len(saves) == 1 and len(sums) == 1, "one file written and read once, however many artifacts are linked"
    assert len([p for p in (tmp_path / "a").iterdir() if p.name.startswith(later)]) == 1
    assert _values(rt, later) == [[i] for i in range(6)]


def test_every_state_still_lists_every_artifact(rt):
    first = _frame(rt, "a", [1])
    second = _frame(rt, "b", [2])
    third = _plain(rt)
    _settle(rt)

    assert _values(rt, first) == [[1]]
    assert _values(rt, second) == [[1], [2]]
    assert _values(rt, third) == [[1], [2]]
    assert rt.storage.load_output_artifact_state_id(third) is None, "a link is not the state's own output"


def test_a_link_file_of_an_older_version_still_reads(rt):
    """Before 0.12 a link file held one target, `{"parent_artifact_state_id": ...}`: stored histories keep reading."""
    made = _frame(rt, "a", [7, 8])
    _settle(rt)
    own = rt.storage.load_output_artifact_state_id(made)
    old = rt.storage.save_artifact("old-state", None, kind="artifact_alias", parent_artifact_state_id=own)
    con = rt.storage._connect()
    try:
        artifact_id = con.execute("SELECT artifact_id FROM artifact_states WHERE artifact_state_id = ?", [own]).fetchone()[0]
        con.execute("INSERT INTO artifact_states VALUES (?,?,?,?,?,?,?)", ["old-link", artifact_id, made, ALIAS, "sha256:x", old, 1])
        con.commit()
    finally:
        con.close()

    assert list(rt.storage.load_artifact("old-link")["v"]) == [7, 8]
