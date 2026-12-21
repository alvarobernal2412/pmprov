"""Readers take a state's artifacts from its mapping rows when it has any, and from its artifact rows otherwise."""
import pandas as pd
import pytest

from tests.tracker.old_form import record_like_0_11
from tracker import DuckDBSQLiteBackend, RuntimeTracker


@pytest.fixture
def rt(tmp_path):
    return RuntimeTracker(DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), "s1")


@pytest.fixture
def old_rt(rt, monkeypatch):
    """A tracker that records like 0.11: stand-in rows for untouched artifacts, no mapping rows."""
    return record_like_0_11(rt, monkeypatch)


def _frame(rt, name, values):
    rt.trace_step(func=lambda: pd.DataFrame({"v": values}), func_name=f"make_{name}", raw_line=f"{name} = make_{name}()",
                  args=[], kwargs={}, targets=[name])
    rt.storage.settle()
    return rt._current_state_id


def _plain(rt, i=0):
    rt.trace_step(func=lambda n: None, func_name="note", raw_line=f"note({i})", args=[i], kwargs={}, targets=[])
    rt.storage.settle()
    return rt._current_state_id


def _version(rt, state_id):
    return rt.storage.load_output_artifact_state_id(state_id)


def _artifact(rt, version):
    return rt.storage.load_artifact_refs([version])[version]["artifact_id"]


def _map(rt, state_id, mapping):
    getattr(rt, "write_mapping", rt.storage.save_state_artifacts_async)(state_id, mapping)
    rt.storage.settle()


def _listed(rt, state_id):
    return [x["artifact_state_id"] for x in rt.storage.load_state_artifacts(state_id)]


def test_a_mapped_state_lists_its_mapped_versions(old_rt):
    rt = old_rt
    sa, _sb = _frame(rt, "a", [1]), _frame(rt, "b", [2])
    p = _plain(rt)
    v_a = _version(rt, sa)
    _map(rt, p, {_artifact(rt, v_a): v_a})

    assert _listed(rt, p) == [v_a]


def test_an_unmapped_state_lists_its_rows_as_before(old_rt):
    rt = old_rt
    _frame(rt, "a", [1]); _frame(rt, "b", [2])
    p = _plain(rt)
    con = rt.storage._connect(read_only=True)
    try:
        rows = con.execute("SELECT artifact_state_id FROM artifact_states WHERE analysis_state_id = ?", [p]).fetchall()
    finally:
        con.close()

    assert rows and sorted(_listed(rt, p)) == sorted(r[0] for r in rows)


def test_states_rich_gives_the_mapped_versions(old_rt):
    rt = old_rt
    sa, _sb = _frame(rt, "a", [1]), _frame(rt, "b", [2])
    p = _plain(rt)
    v_a = _version(rt, sa)
    _map(rt, p, {_artifact(rt, v_a): v_a})

    rich = {s["state_id"]: s for s in rt.storage.load_states_rich(rt._history.history_id)}

    assert rich[p]["artifact_state_ids"] == [v_a]
    assert rich[sa]["artifact_state_ids"]  # an unmapped state keeps its rows


def test_states_rich_reads_no_artifact_row_of_a_mapped_state(rt, monkeypatch):
    """A history recorded with mapping rows is read from them: its own artifact rows are not fetched as well."""
    _frame(rt, "a", [1])
    _frame(rt, "b", [2])
    _plain(rt)
    before = rt.storage.load_states_rich(rt._history.history_id)
    fetched, connect = [], rt.storage._connect

    class Counting:
        def __init__(self, con):
            self._con = con

        def execute(self, sql, *args):
            rows = self._con.execute(sql, *args).fetchall()
            fetched.append((sql, len(rows)))
            return type("Rows", (), {"fetchall": lambda _self: rows})()

        def __getattr__(self, name):
            return getattr(self._con, name)

    monkeypatch.setattr(rt.storage, "_connect", lambda read_only=False: Counting(connect(read_only)))
    after = rt.storage.load_states_rich(rt._history.history_id)

    assert after == before
    assert [n for sql, n in fetched if "FROM artifact_states" in sql] == [0]


def test_a_state_whose_mapping_was_never_stored_still_reads(rt):
    sa = _frame(rt, "a", [1])
    _frame(rt, "b", [2])
    p = _plain(rt)

    assert _listed(rt, p)
    assert any(s["state_id"] == p and s["artifact_state_ids"] for s in rt.storage.load_states_rich(rt._history.history_id))
    assert _version(rt, sa) is not None
    assert rt.storage.load_artifact_lifecycle(sa)
    assert rt.storage.load_artifact_lifecycle(p) == []


def test_lifecycle_starts_from_the_states_own_version(rt):
    _frame(rt, "a", [1])
    sb = _frame(rt, "b", [2])
    rt.trace_step(func=lambda: pd.DataFrame({"v": [3]}), func_name="make_a2", raw_line="a = make_a2()",
                  args=[], kwargs={}, targets=["a"])
    rt.storage.settle()
    sa2 = rt._current_state_id

    chain = rt.storage.load_artifact_lifecycle(sa2)

    assert chain and sa2 in [c["state_id"] for c in chain]
    assert sb not in [c["state_id"] for c in chain]
    assert {c["func_name"] for c in chain} >= {"make_a2"}


def test_lifecycle_of_a_mapped_artifact_lists_each_version_once(rt):
    sa = _frame(rt, "a", [1])
    v1 = _version(rt, sa)
    rt.trace_step(func=lambda: pd.DataFrame({"v": [2]}), func_name="make_a2", raw_line="a = make_a2()",
                  args=[], kwargs={}, targets=["a"])
    rt.storage.settle()
    sa2 = rt._current_state_id
    v2 = _version(rt, sa2)
    p = _plain(rt)
    art = _artifact(rt, v2)  # the mapping is written by hand: v1 and v2 stand as two versions of one artifact
    _map(rt, sa, {art: v1})
    _map(rt, sa2, {art: v2})
    _map(rt, p, {art: v2})

    chain = rt.storage.load_artifact_lifecycle(sa2)

    assert [c["state_id"] for c in chain] == [sa, sa2]
    assert [c["func_name"] for c in chain] == ["make_a", "make_a2"]


def test_lifecycle_lists_a_version_stored_with_a_fresh_id_at_the_state_that_first_lists_it(rt):
    frame = pd.DataFrame({"v": [1]})
    rt.trace_step(func=lambda: frame, func_name="make_a", raw_line="a = make_a()", args=[], kwargs={}, targets=["a"])
    sa = rt._current_state_id

    def mutate():
        frame["z"] = 9

    # The step targets nothing: the change is stored as a new version of a, whose row carries a fresh id.
    rt.trace_step(func=mutate, func_name="mutate", raw_line="mutate()", args=[], kwargs={}, targets=[])
    sm = rt._current_state_id
    _plain(rt)
    changed = rt.storage.load_state_artifact_map(sm)

    chain = rt.storage.load_artifact_lifecycle(sa)

    assert [c["state_id"] for c in chain] == [sa, sm]
    assert [c["func_name"] for c in chain] == ["make_a", "mutate"]
    assert len(changed) == 1
    assert chain[1]["content_ref"] == rt.storage.load_artifact_path(next(iter(changed.values())))


def test_the_visualisation_takes_the_states_own_artifact(rt):
    pytest.importorskip("networkx")
    pytest.importorskip("plotly")
    from tracker import visualizations

    sa = _frame(rt, "a", [1, 2, 3])
    _frame(rt, "b", [4])
    p = _plain(rt)
    v_a = _version(rt, sa)
    con = rt.storage._connect(read_only=True)
    try:
        own = con.execute("SELECT mime_type, size_bytes FROM artifact_states WHERE artifact_state_id = ?",
                          [v_a]).fetchone()
    finally:
        con.close()

    pairs = visualizations._artifact_by_state(rt.storage, rt._history.history_id)

    assert pairs[sa] == tuple(own)
    assert p not in pairs


def test_lifecycle_keeps_to_the_branch_of_the_state(rt):
    """Two branches from one state both rebind x: a state's lifecycle lists its own line of versions only."""
    def make(n):
        rt.trace_step(func=lambda v: pd.DataFrame({"v": [v]}), func_name="make_x", raw_line="x = make_x(n)",
                      args=[n], kwargs={}, targets=["x"])
        rt.storage.settle()
        return rt._current_state_id

    s0 = make(0)
    a1, a2 = make(1), make(2)
    rt.checkout(s0)
    b1, b2 = make(10), make(11)
    assert _artifact(rt, _version(rt, b2)) == _artifact(rt, _version(rt, a2))  # one artifact on both branches

    def line(state_id):
        return [c["state_id"] for c in rt.storage.load_artifact_lifecycle(state_id)]

    assert line(a1) == line(a2) == [s0, a1, a2]
    assert line(b1) == line(b2) == [s0, b1, b2]
    assert line(s0) == [s0, a1, a2]  # the branch the state is on


def _line_of_whole_history(con, state_id):
    """The line as it was worked out from every state of the history (the rule `_line_of` must keep)."""
    rows = con.execute(
        "SELECT state_id, branch_id, derived_from_state_id FROM analysis_states WHERE history_id = "
        "(SELECT history_id FROM analysis_states WHERE state_id = ?)", [state_id]).fetchall()
    branch_of = {r[0]: r[1] for r in rows}
    parent_of = {r[0]: r[2] for r in rows}
    line, state = set(), state_id
    while state and state not in line:
        line.add(state)
        state = parent_of.get(state)
    children = {}
    for child, parent in parent_of.items():
        if parent and branch_of[child] == branch_of.get(state_id):
            children.setdefault(parent, []).append(child)
    todo = [state_id]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in line:
                line.add(child)
                todo.append(child)
    return line


def test_the_line_of_a_state_is_the_same_as_worked_out_from_the_whole_history(rt):
    """Branches off branches, and a branch continued after another one left it."""
    def make(n):
        rt.trace_step(func=lambda v: pd.DataFrame({"v": [v]}), func_name="make_x", raw_line="x = make_x(n)",
                      args=[n], kwargs={}, targets=["x"])
        rt.storage.settle()
        return rt._current_state_id

    s0 = make(0)
    a1, a2 = make(1), make(2)
    rt.checkout(a1)
    b1, b2 = make(10), make(11)
    rt.checkout(b1)
    c1 = make(20)
    rt.checkout(s0)
    d1 = make(30)
    states = [s0, a1, a2, b1, b2, c1, d1]

    con = rt.storage._connect(read_only=True)
    try:
        everything = [r[0] for r in con.execute("SELECT state_id FROM analysis_states").fetchall()]
        assert set(states) <= set(everything)
        for state in everything:
            assert rt.storage._line_of(con, state) == _line_of_whole_history(con, state), state
        assert rt.storage._line_of(con, c1) >= {s0, a1, b1, c1} and not rt.storage._line_of(con, c1) & {a2, b2, d1}
        assert rt.storage._line_of(con, "no such state") == {"no such state"}
    finally:
        con.close()


def test_the_line_of_a_state_does_not_read_the_whole_history(rt):
    def make(n):
        rt.trace_step(func=lambda v: pd.DataFrame({"v": [v]}), func_name="make_x", raw_line="x = make_x(n)",
                      args=[n], kwargs={}, targets=["x"])
        rt.storage.settle()
        return rt._current_state_id

    s0 = make(0)
    for n in range(1, 6):
        make(n)
    rt.checkout(s0)
    b1 = make(10)

    fetched, con = [], rt.storage._connect(read_only=True)

    class Spy:
        def execute(self, sql, *args):
            result = con.execute(sql, *args)
            rows = result.fetchall()
            fetched.append(len(rows))
            return type("Rows", (), {"fetchall": staticmethod(lambda: rows)})()

    try:
        total = con.execute("SELECT COUNT(*) FROM analysis_states").fetchone()[0]
        line = rt.storage._line_of(Spy(), b1)
    finally:
        con.close()
    assert b1 in line and s0 in line
    assert total >= 8 and max(fetched) < total - 3  # the five states of the other branch are never fetched


def test_states_rich_without_artifacts_reads_no_artifact_table(rt, monkeypatch):
    _frame(rt, "a", [1])
    _plain(rt)
    full = rt.storage.load_states_rich(rt._history.history_id)
    sql, connect = [], rt.storage._connect

    class Spy:
        def __init__(self, con):
            self._con = con

        def execute(self, statement, *args):
            sql.append(statement)
            return self._con.execute(statement, *args)

        def __getattr__(self, name):
            return getattr(self._con, name)

    monkeypatch.setattr(rt.storage, "_connect", lambda read_only=False: Spy(connect(read_only)))
    bare = rt.storage.load_states_rich(rt._history.history_id, with_artifacts=False)

    assert not any("state_artifacts" in s or "artifact_states" in s for s in sql)
    assert bare == [{**state, "artifact_state_ids": []} for state in full]
    assert any(state["artifact_state_ids"] for state in full)
    assert rt.storage.load_states_rich(rt._history.history_id) == full
