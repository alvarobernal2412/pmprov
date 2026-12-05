import threading

import pandas as pd
import pytest

from models.agents import Agent, AgentType
from models.annotations import AnnotatableType
from tracker.runtime import RuntimeTracker
from tracker.storage import DuckDBSQLiteBackend as StorageBackend


@pytest.fixture
def storage(tmp_path):
    return StorageBackend(db_path=tmp_path / "prov.db", artifact_dir=tmp_path / "art")


@pytest.fixture
def rt(storage):
    return RuntimeTracker(storage=storage, session_id="t", history_name="test")


def settle(rt):
    rt.storage._executor.submit(lambda: None).result()


def step(rt, name="s", **kw):
    """Record one traced step; return its step detail."""
    rt.trace_step(func=lambda df: df.assign(x=1), func_name=name, raw_line=f"df={name}(df)",
                  args=[pd.DataFrame({"a": [1]})], kwargs={}, **kw)
    settle(rt)
    return rt.storage.load_state_detail(rt._current_state_id)


def ui_step(rt, **kw):
    rt.trace_ui_step(widget_type="slider", changed={"v": 1}, **kw)
    settle(rt)
    return rt.storage.load_state_detail(rt._current_state_id)


def note_author(rt, **kw):
    ann_id = rt.annotate([(AnnotatableType.ANALYSIS_STATE, rt._current_state_id)], "hi", **kw)
    (row,) = rt.storage.load_annotations(AnnotatableType.ANALYSIS_STATE.value, rt._current_state_id)
    assert row["annotation_id"] == ann_id
    return row["agent_id"]


def agent_rows(rt):
    return rt.storage.load_agents(rt._history.history_id)


def test_default_attribution_is_the_human(rt):
    assert rt.current_agent is rt._agent
    assert step(rt)["agent"]["agent_id"] == rt._agent.agent_id
    assert ui_step(rt)["agent"]["agent_id"] == rt._agent.agent_id
    assert note_author(rt) == rt._agent.agent_id


def test_acting_as_attributes_step_ui_step_and_annotation(rt):
    ai = rt.register_agent("claude", model="claude-fable-5-2", config={"effort": "high"})
    with rt.acting_as(ai):
        assert rt.current_agent.agent_id == ai.agent_id
        detail = step(rt)
        assert detail["agent"]["agent_id"] == ai.agent_id
        assert detail["agent"]["agent_type"] == "ai"
        assert detail["agent"]["model"] == "claude-fable-5-2"
        assert detail["agent"]["config"] == {"effort": "high"}
        assert ui_step(rt)["agent"]["agent_id"] == ai.agent_id
        assert note_author(rt) == ai.agent_id
    assert rt.current_agent is rt._agent
    assert step(rt, "s2")["agent"]["agent_id"] == rt._agent.agent_id


def test_nested_blocks_restore_in_order(rt):
    a = rt.register_agent("a")
    b = rt.register_agent("b")
    with rt.acting_as(a):
        with rt.acting_as(b):
            assert rt.current_agent.agent_id == b.agent_id
        assert rt.current_agent.agent_id == a.agent_id
    assert rt.current_agent is rt._agent


def test_exception_inside_block_restores_previous_actor(rt):
    a = rt.register_agent("a")
    b = rt.register_agent("b")
    with rt.acting_as(a):
        with pytest.raises(RuntimeError):
            with rt.acting_as(b):
                raise RuntimeError("boom")
        assert rt.current_agent.agent_id == a.agent_id
    with pytest.raises(RuntimeError):
        with rt.acting_as(a):
            raise RuntimeError("boom")
    assert rt.current_agent is rt._agent


def test_step_from_another_thread_inside_block_carries_the_agent(rt):
    ai = rt.register_agent("claude")
    result = {}

    def work():
        result["detail"] = step(rt)

    with rt.acting_as(ai):
        t = threading.Thread(target=work)
        t.start()
        t.join()
    assert result["detail"]["agent"]["agent_id"] == ai.agent_id


def test_agent_override_inside_and_outside_a_block(rt):
    a = rt.register_agent("a")
    b = rt.register_agent("b")
    assert step(rt, agent=a)["agent"]["agent_id"] == a.agent_id
    assert rt.current_agent is rt._agent
    with rt.acting_as(a):
        assert step(rt, "s2", agent=b)["agent"]["agent_id"] == b.agent_id
        assert ui_step(rt, agent=b)["agent"]["agent_id"] == b.agent_id
        assert note_author(rt, agent=b) == b.agent_id
        assert rt.current_agent.agent_id == a.agent_id
        assert step(rt, "s3", agent=rt._agent)["agent"]["agent_id"] == rt._agent.agent_id


def test_register_twice_with_equal_inputs_is_one_agent(rt):
    first = rt.register_agent("claude", model="m", config={"a": 1, "b": 2})
    second = rt.register_agent("claude", model="m", config={"b": 2, "a": 1})
    assert first.agent_id == second.agent_id
    assert first.agent_id.startswith("claude-")
    assert len(first.agent_id) == len("claude-") + 12
    assert [r["agent_id"] for r in agent_rows(rt)].count(first.agent_id) == 1


def test_changed_config_is_a_new_agent_and_old_steps_keep_their_config(rt):
    first = rt.register_agent("claude", model="m", config={"effort": "low"})
    with rt.acting_as(first):
        old_step = step(rt)["step_id"]
    second = rt.register_agent("claude", model="m", config={"effort": "high"})
    assert second.agent_id != first.agent_id
    assert {r["agent_id"] for r in agent_rows(rt)} >= {first.agent_id, second.agent_id}
    assert len([r for r in agent_rows(rt) if r["name"] == "claude"]) == 2
    assert rt.storage.load_step_detail(old_step)["agent"]["config"] == {"effort": "low"}


def test_explicit_agent_id_and_agents_listing(rt):
    ai = rt.register_agent("claude", agent_id="claude-run-1")
    assert ai.agent_id == "claude-run-1"
    assert ai.agent_type is AgentType.AI
    ids = [a.agent_id for a in rt.agents()]
    assert set(ids) == {rt._agent.agent_id, "claude-run-1"}
    assert all(isinstance(a, Agent) for a in rt.agents())


def test_unregistered_agent_is_refused(rt):
    stranger = Agent(agent_id="x", agent_type=AgentType.AI, name="x")
    with pytest.raises(ValueError):
        with rt.acting_as(stranger):
            pass
    with pytest.raises(ValueError):
        step(rt, agent=stranger)
    with pytest.raises(ValueError):
        ui_step(rt, agent=stranger)
    with pytest.raises(ValueError):
        note_author(rt, agent=stranger)


def test_session_human_counts_as_registered(rt):
    with rt.acting_as(rt._agent):
        assert rt.current_agent is rt._agent


def test_non_serialisable_config_is_refused(rt):
    with pytest.raises(ValueError):
        rt.register_agent("claude", config={"f": object()})
    with pytest.raises(ValueError):
        rt.register_agent("claude", agent_id="fixed", config={"f": object()})
    assert [a.agent_id for a in rt.agents()] == [rt._agent.agent_id]


def test_resume_keeps_agents_registered_and_does_not_duplicate(storage):
    rt1 = RuntimeTracker(storage=storage, session_id="t", history_name="test")
    ai = rt1.register_agent("claude", model="m", config={"effort": "high"})
    with rt1.acting_as(ai):
        step(rt1)
    history_id = rt1._history.history_id

    rt2 = RuntimeTracker.resume(storage, history_id, session_id="t2")
    assert rt2.current_agent is rt2._agent
    with rt2.acting_as(ai):  # registered through the database, no register call
        assert rt2.current_agent.agent_id == ai.agent_id
    again = rt2.register_agent("claude", model="m", config={"effort": "high"})
    assert again.agent_id == ai.agent_id
    rows = storage.load_agents(history_id)
    assert [r["agent_id"] for r in rows].count(ai.agent_id) == 1
    assert {a.agent_id for a in rt2.agents()} == {rt2._agent.agent_id, ai.agent_id}


def test_same_agent_in_two_histories_of_one_database(storage):
    rt_a = RuntimeTracker(storage=storage, session_id="t", history_name="A")
    ai_a = rt_a.register_agent("claude", model="m", config={"effort": "high"})
    with rt_a.acting_as(ai_a):
        step(rt_a)
    rt_b = RuntimeTracker(storage=storage, session_id="t", history_name="B")
    ai_b = rt_b.register_agent("claude", model="m", config={"effort": "high"})
    assert ai_b.agent_id == ai_a.agent_id

    human = rt_a._agent.agent_id
    assert rt_b._agent.agent_id == human  # same username in both histories
    for rt in (rt_a, rt_b):
        ids = {r["agent_id"] for r in storage.load_agents(rt._history.history_id)}
        assert ids == {human, ai_a.agent_id}

    resumed = RuntimeTracker.resume(storage, rt_a._history.history_id, session_id="t2")
    with resumed.acting_as(ai_a):
        assert resumed.current_agent.agent_id == ai_a.agent_id
    assert {a.agent_id for a in resumed.agents()} == {human, ai_a.agent_id}
    assert resumed.register_agent("claude", model="m", config={"effort": "high"}).agent_id == ai_a.agent_id


def test_reusing_an_agent_id_with_other_details_is_refused(storage):
    rt_a = RuntimeTracker(storage=storage, session_id="t", history_name="A")
    old = rt_a.register_agent("claude", model="m-old", agent_id="claude-fixed")
    with rt_a.acting_as(old):
        old_step = step(rt_a)["step_id"]
    rt_b = RuntimeTracker(storage=storage, session_id="t", history_name="B")
    with pytest.raises(ValueError, match="claude-fixed"):
        rt_b.register_agent("claude", model="m-new", agent_id="claude-fixed")
    assert "claude-fixed" not in {a.agent_id for a in rt_b.agents()}
    with pytest.raises(ValueError):  # not left in the in-memory registry either
        with rt_b.acting_as(old):
            pass
    assert storage.load_step_detail(old_step)["agent"]["model"] == "m-old"

    same = rt_b.register_agent("claude", model="m-old", agent_id="claude-fixed")
    assert same.agent_id == "claude-fixed"
    assert "claude-fixed" in {a.agent_id for a in rt_b.agents()}


def test_human_constructor_cannot_take_over_an_ai_agent_id(storage):
    rt = RuntimeTracker(storage=storage, session_id="t", history_name="A")
    rt.register_agent("claude", model="m", agent_id="claude-fixed")
    with pytest.raises(ValueError, match="claude-fixed"):
        RuntimeTracker(storage=storage, session_id="t", agent_id="claude-fixed", history_name="B")


def test_overlapping_blocks_from_two_threads_do_not_stick(rt):
    p = rt.register_agent("p")
    q = rt.register_agent("q")
    p_in, q_in, p_out, q_out = (threading.Event() for _ in range(4))
    seen = {}

    def one():
        with rt.acting_as(p):
            p_in.set()
            q_in.wait()
            p_out.wait()
        seen["p_done"] = True

    def two():
        p_in.wait()
        with rt.acting_as(q):
            q_in.set()
            p_out.set()
            while "p_done" not in seen:
                pass  # deterministic: spin until thread one has left its block
            seen["while_only_q"] = rt.current_agent.agent_id
            q_out.set()

    threads = [threading.Thread(target=one), threading.Thread(target=two)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert seen["while_only_q"] == q.agent_id
    assert rt.current_agent is rt._agent


def test_begin_and_end_acting_across_threads(rt):
    ai = rt.register_agent("claude")
    token = rt.begin_acting(ai)
    assert rt.current_agent.agent_id == ai.agent_id
    t = threading.Thread(target=lambda: rt.end_acting(token))
    t.start()
    t.join(timeout=10)
    assert rt.current_agent is rt._agent


def test_end_acting_twice_is_a_noop(rt):
    a = rt.register_agent("a")
    b = rt.register_agent("b")
    outer = rt.begin_acting(a)
    inner = rt.begin_acting(b)
    rt.end_acting(inner)
    rt.end_acting(inner)
    assert rt.current_agent.agent_id == a.agent_id
    rt.end_acting(outer)
    rt.end_acting(outer)
    assert rt.current_agent is rt._agent


def test_register_agent_accepts_the_type_as_a_string(rt):
    assert rt.register_agent("h", agent_type="human").agent_type is AgentType.HUMAN
    with pytest.raises(ValueError):
        rt.register_agent("x", agent_type="robot")
