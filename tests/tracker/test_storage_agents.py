import pandas as pd
import pytest

from models.agents import Agent, AgentType
from tracker.runtime import RuntimeTracker
from tracker.storage import DuckDBSQLiteBackend as StorageBackend, _BACKEND

_OLD_AGENTS_DDL = (
    "CREATE TABLE agents (agent_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, "
    "agent_type VARCHAR NOT NULL, username VARCHAR)"
)

AI = Agent(agent_id="ai-1", agent_type=AgentType.AI, name="claude", model="claude-fable-5-2",
           config={"effort": "high", "tools": ["a", "b"]})


def _write(storage, agent, history_id="h1"):
    storage._executor.submit(storage._write_agent, agent, history_id).result()


@pytest.fixture
def storage(tmp_path):
    return StorageBackend(db_path=tmp_path / "prov.db", artifact_dir=tmp_path / "art")


@pytest.fixture
def rt(storage):
    return RuntimeTracker(storage=storage, session_id="t", history_name="test")


def _step(rt, agent):
    """Record one step as `agent` (Task 1 has no acting_as yet: swap the stamped agent)."""
    human = rt._agent
    rt._agent = agent
    try:
        rt.trace_step(func=lambda df: df.assign(x=1), func_name="s", raw_line="df=s(df)",
                      args=[pd.DataFrame({"a": [1]})], kwargs={})
    finally:
        rt._agent = human
    rt.storage._executor.submit(lambda: None).result()
    return rt.storage.load_state_detail(rt._current_state_id)


def test_agent_round_trips_through_storage(storage):
    _write(storage, AI)
    rows = storage.load_agents("h1")
    assert rows == [{"agent_id": "ai-1", "agent_type": "ai", "username": None, "name": "claude",
                     "model": "claude-fable-5-2", "config": {"effort": "high", "tools": ["a", "b"]}}]


def test_load_agents_is_scoped_to_history(storage):
    _write(storage, AI, "h1")
    _write(storage, Agent(agent_id="u", agent_type=AgentType.HUMAN, username="bob"), "h2")
    assert [r["agent_id"] for r in storage.load_agents("h1")] == ["ai-1"]
    assert storage.load_agents("nope") == []


def test_human_agent_round_trips_with_empty_config(storage):
    _write(storage, Agent(agent_id="u", agent_type=AgentType.HUMAN, username="bob"))
    (row,) = storage.load_agents("h1")
    assert (row["username"], row["name"], row["model"], row["config"]) == ("bob", None, None, {})


def test_old_four_column_database_opens_reads_and_accepts_ai_agent(tmp_path):
    db = tmp_path / "old.db"
    if _BACKEND == "duckdb":
        import duckdb
        con = duckdb.connect(str(db))
    else:
        import sqlite3
        con = sqlite3.connect(str(db))
    con.execute(_OLD_AGENTS_DDL)
    con.execute("INSERT INTO agents VALUES ('old', 'h1', 'human', 'bob')")
    if _BACKEND != "duckdb":
        con.commit()
    con.close()

    storage = StorageBackend(db_path=db, artifact_dir=tmp_path / "art")
    (row,) = storage.load_agents("h1")
    assert row == {"agent_id": "old", "agent_type": "human", "username": "bob",
                   "name": None, "model": None, "config": {}}

    _write(storage, AI)
    assert {r["agent_id"]: r["model"] for r in storage.load_agents("h1")} == {
        "old": None, "ai-1": "claude-fable-5-2"}
    # reopening an already migrated database is fine too
    StorageBackend(db_path=db, artifact_dir=tmp_path / "art")


def test_step_detail_contains_model_info(rt):
    _write(rt.storage, AI, rt._history.history_id)
    detail = _step(rt, AI)
    assert detail["agent"] == {"agent_id": "ai-1", "agent_type": "ai", "username": None,
                               "name": "claude", "model": "claude-fable-5-2",
                               "config": {"effort": "high", "tools": ["a", "b"]}}
    step_detail = rt.storage.load_step_detail(detail["step_id"])
    assert step_detail["agent"] == detail["agent"]


def test_step_detail_of_human_step_has_empty_model_info(rt):
    detail = _step(rt, rt._agent)
    assert detail["agent"]["agent_id"] == rt._agent.agent_id
    assert detail["agent"]["agent_type"] == "human"
    assert detail["agent"]["model"] is None
    assert detail["agent"]["config"] == {}


def test_fork_keeps_name_model_and_config(rt):
    _write(rt.storage, AI, rt._history.history_id)
    detail = _step(rt, AI)
    new_history = rt.storage.materialize_curated_history([detail["step_id"]], name="fork")
    (row,) = rt.storage.load_agents(new_history)
    assert row["agent_type"] == "ai"
    assert (row["name"], row["model"], row["config"]) == (
        "claude", "claude-fable-5-2", {"effort": "high", "tools": ["a", "b"]})


def test_history_export_carries_model_info(rt):
    _write(rt.storage, AI, rt._history.history_id)
    _step(rt, AI)
    (event,) = rt.get_history()["events"]
    assert event["agent"]["model"] == "claude-fable-5-2"
    assert event["agent"]["config"] == {"effort": "high", "tools": ["a", "b"]}
