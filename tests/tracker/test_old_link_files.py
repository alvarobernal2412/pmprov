"""
Histories recorded before 0.12 keep their link files, and their links are read right all the same.

Before 0.12 a step wrote one file per artifact it left untouched, all of them under the same name, so the file kept
the last target only and every link of that step read back as that one artifact. The stored files are left as they
are: a link whose file names a state of another artifact is read from the rows instead.
"""
import pandas as pd
import pytest

from models import ArtifactState
from tracker import DuckDBSQLiteBackend, RuntimeTracker
from tracker import runtime as runtime_module

ALIAS = "application/x-pmprov-ui-alias+json"


def _link_as_before_0_12(self, output_state_id, touched_artifact_id=None):
    """`RuntimeTracker._link_untouched_artifacts` as it was in 0.11."""
    for artifact_id, latest_state_id in list(self._artifact_id_to_latest_state.items()):
        if artifact_id == touched_artifact_id or (
            isinstance(touched_artifact_id, (set, frozenset)) and artifact_id in touched_artifact_id
        ):
            continue
        alias_path = self.storage.save_artifact(output_state_id, None, kind="artifact_alias",
                                                parent_artifact_state_id=latest_state_id)
        checksum_hex, size_bytes = runtime_module._checksum_and_size(alias_path)
        alias_state = ArtifactState(
            artifact_state_id=runtime_module._uid(), artifact_id=artifact_id, analysis_state_id=output_state_id,
            mime_type=ALIAS, checksum=f"sha256:{checksum_hex}", content_ref=alias_path, size_bytes=size_bytes,
        )
        self.storage.save_artifact_records_async(None, alias_state, self._history.history_id)
        self._artifact_id_to_latest_state[artifact_id] = alias_state.artifact_state_id


@pytest.fixture
def rt(tmp_path, monkeypatch):
    monkeypatch.setattr(RuntimeTracker, "_link_untouched_artifacts", _link_as_before_0_12)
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


def _values(rt, state_id):
    return [list(rt.storage.load_artifact(a["artifact_state_id"])["v"]) for a in rt.storage.load_state_artifacts(state_id)]


def test_the_links_of_an_old_step_read_back_as_their_own_artifacts(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3, 4, 5])
    _frame(rt, "c", [6])
    later = _plain(rt)
    _settle(rt)

    assert _values(rt, later) == [[1, 2], [3, 4, 5], [6]]


def test_an_old_link_reads_back_after_many_steps(rt):
    _frame(rt, "a", [1, 2])
    _frame(rt, "b", [3])
    for i in range(12):
        last = _plain(rt, i)
    _settle(rt)

    assert _values(rt, last) == [[1, 2], [3]]


def test_an_old_link_is_the_artifact_as_it_was_at_its_state(rt):
    """An artifact stored again later: a link of an earlier state is still the earlier content."""
    frame = pd.DataFrame({"v": [1]})
    rt.trace_step(func=lambda: frame, func_name="make", raw_line="a = make()", args=[], kwargs={}, targets=["a"])
    _frame(rt, "b", [9])
    early = _plain(rt)
    _settle(rt)
    artifact_id = rt._artifact_registry[id(frame)]
    before = {a["artifact_id"]: a["artifact_state_id"] for a in rt.storage.load_state_artifacts(early)}[artifact_id]

    def grow(f):
        f.loc[len(f)] = [2]
        return f

    rt.trace_step(func=grow, func_name="grow", raw_line="a = grow(a)", args=[frame], kwargs={}, targets=["a"])
    late = _plain(rt, 1)
    _settle(rt)
    after = {a["artifact_id"]: a["artifact_state_id"] for a in rt.storage.load_state_artifacts(late)}.get(artifact_id)

    assert list(rt.storage.load_artifact(before)["v"]) == [1]
    if after is not None:  # the same artifact, stored again
        assert list(rt.storage.load_artifact(after)["v"]) == [1, 2]


def test_no_stored_file_is_changed_by_reading(rt, tmp_path):
    _frame(rt, "a", [1])
    _frame(rt, "b", [2])
    later = _plain(rt)
    _settle(rt)
    files = {p.name: p.read_bytes() for p in (tmp_path / "a").iterdir()}

    _values(rt, later)

    assert {p.name: p.read_bytes() for p in (tmp_path / "a").iterdir()} == files
