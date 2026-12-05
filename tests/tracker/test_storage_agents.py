import pandas as pd
import pytest

from models.agents import Agent, AgentType
from tracker.runtime import RuntimeTracker
from tracker.storage import DuckDBSQLiteBackend as StorageBackend, _BACKEND, _p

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


def _register_ai(rt):
    return rt.register_agent(AI.name, model=AI.model, config=AI.config, agent_id=AI.agent_id)


def _step(rt, agent=None):
    """Record one step as `agent` (the session's human when None)."""
    rt.trace_step(func=lambda df: df.assign(x=1), func_name="s", raw_line="df=s(df)",
                  args=[pd.DataFrame({"a": [1]})], kwargs={}, agent=agent)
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
    assert [r["agent_id"] for r in storage.load_agents("h1")] == ["old"]  # listed without any link row
    assert storage.load_agents("h2") == []

    _write(storage, AI)
    assert {r["agent_id"]: r["model"] for r in storage.load_agents("h1")} == {
        "old": None, "ai-1": "claude-fable-5-2"}
    # reopening an already migrated database is fine too
    StorageBackend(db_path=db, artifact_dir=tmp_path / "art")


def test_step_detail_contains_model_info(rt):
    detail = _step(rt, _register_ai(rt))
    assert detail["agent"] == {"agent_id": "ai-1", "agent_type": "ai", "username": None,
                               "name": "claude", "model": "claude-fable-5-2",
                               "config": {"effort": "high", "tools": ["a", "b"]}}
    step_detail = rt.storage.load_step_detail(detail["step_id"])
    assert step_detail["agent"] == detail["agent"]


def test_step_detail_of_human_step_has_empty_model_info(rt):
    detail = _step(rt)
    assert detail["agent"]["agent_id"] == rt._agent.agent_id
    assert detail["agent"]["agent_type"] == "human"
    assert detail["agent"]["model"] is None
    assert detail["agent"]["config"] == {}


def test_fork_keeps_name_model_and_config(rt):
    detail = _step(rt, _register_ai(rt))
    new_history = rt.storage.materialize_curated_history([detail["step_id"]], name="fork")
    (row,) = rt.storage.load_agents(new_history)
    assert row["agent_type"] == "ai"
    assert (row["name"], row["model"], row["config"]) == (
        "claude", "claude-fable-5-2", {"effort": "high", "tools": ["a", "b"]})


def test_history_export_carries_model_info(rt):
    _step(rt, _register_ai(rt))
    (event,) = rt.get_history()["events"]
    assert event["agent"]["model"] == "claude-fable-5-2"
    assert event["agent"]["config"] == {"effort": "high", "tools": ["a", "b"]}


def _agent_columns(storage):
    con = storage._connect()
    try:
        return [r[1] for r in con.execute("PRAGMA table_info('agents')").fetchall()]
    finally:
        con.close()


def test_reopening_a_migrated_database_leaves_seven_columns(tmp_path):
    for _ in range(2):
        s = StorageBackend(db_path=tmp_path / "prov.db", artifact_dir=tmp_path / "art")
    assert _agent_columns(s) == ["agent_id", "history_id", "agent_type", "username",
                                 "name", "model", "config"]


def test_old_database_migrates_once_to_seven_columns(tmp_path):
    db = tmp_path / "old.db"
    if _BACKEND == "duckdb":
        import duckdb
        con = duckdb.connect(str(db))
    else:
        import sqlite3
        con = sqlite3.connect(str(db))
    con.execute(_OLD_AGENTS_DDL)
    if _BACKEND != "duckdb":
        con.commit()
    con.close()
    for _ in range(2):
        s = StorageBackend(db_path=db, artifact_dir=tmp_path / "art")
    assert _agent_columns(s) == ["agent_id", "history_id", "agent_type", "username",
                                 "name", "model", "config"]


def test_same_agent_in_two_histories_is_listed_in_both(storage):
    _write(storage, AI, "A")
    _write(storage, AI, "B")
    _write(storage, AI, "B")  # writing twice adds no duplicate
    assert [r["agent_id"] for r in storage.load_agents("A")] == ["ai-1"]
    assert [r["agent_id"] for r in storage.load_agents("B")] == ["ai-1"]


def test_fork_links_its_new_agent_to_the_new_history(rt):
    detail = _step(rt, _register_ai(rt))
    new_history = rt.storage.materialize_curated_history([detail["step_id"]], name="fork")
    con = rt.storage._connect()
    try:
        links = con.execute("SELECT agent_id FROM history_agents WHERE history_id = ?",
                            _p(new_history)).fetchall()
    finally:
        con.close()
    assert len(links) == 1


def _raw(db):
    if _BACKEND == "duckdb":
        import duckdb
        return duckdb.connect(str(db))
    import sqlite3
    return sqlite3.connect(str(db))


def _build_0_10_0_database(db):
    """Two histories, one human agent row homed in h2, one step per history by that agent."""
    con = _raw(db)
    con.execute(_OLD_AGENTS_DDL)
    con.execute("CREATE TABLE analysis_histories (history_id VARCHAR PRIMARY KEY, name VARCHAR, "
                "created_at VARCHAR NOT NULL, active_state_id VARCHAR)")
    con.execute("CREATE TABLE analysis_branches (branch_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, "
                "name VARCHAR NOT NULL, starts_at_state_id VARCHAR NOT NULL)")
    con.execute("CREATE TABLE analysis_states (state_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, "
                "branch_id VARCHAR NOT NULL, produced_by_step_id VARCHAR, derived_from_state_id VARCHAR, "
                "timestamp VARCHAR NOT NULL)")
    con.execute("CREATE TABLE analysis_steps (step_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, "
                "input_state_id VARCHAR NOT NULL, output_state_id VARCHAR NOT NULL, agent_id VARCHAR NOT NULL, "
                "env_id VARCHAR NOT NULL, operation_id VARCHAR NOT NULL, func_name VARCHAR NOT NULL, "
                "raw_line VARCHAR, param_fingerprint VARCHAR, timestamp VARCHAR NOT NULL)")
    con.execute("INSERT INTO agents VALUES ('bob', 'h2', 'human', 'bob')")
    for h in ("h1", "h2"):
        con.execute("INSERT INTO analysis_histories VALUES (?,?,?,?)", _p(h, h, "2026-01-01", f"{h}-s1"))
        con.execute("INSERT INTO analysis_branches VALUES (?,?,?,?)", _p(f"{h}-b", h, "main", f"{h}-s0"))
        con.execute("INSERT INTO analysis_states VALUES (?,?,?,?,?,?)",
                    _p(f"{h}-s0", h, f"{h}-b", None, None, "2026-01-01"))
        con.execute("INSERT INTO analysis_states VALUES (?,?,?,?,?,?)",
                    _p(f"{h}-s1", h, f"{h}-b", f"{h}-st", f"{h}-s0", "2026-01-01"))
        con.execute("INSERT INTO analysis_steps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    _p(f"{h}-st", h, f"{h}-s0", f"{h}-s1", "bob", "e", "o", "f", "", "", "2026-01-01"))
    if _BACKEND != "duckdb":
        con.commit()
    con.close()


def test_0_10_0_database_with_a_shared_agent_lists_it_in_both_histories(tmp_path):
    db = tmp_path / "old.db"
    _build_0_10_0_database(db)
    storage = StorageBackend(db_path=db, artifact_dir=tmp_path / "art")
    assert [r["agent_id"] for r in storage.load_agents("h1")] == ["bob"]
    assert [r["agent_id"] for r in storage.load_agents("h2")] == ["bob"]

    RuntimeTracker.resume(storage, "h1", session_id="t", agent_id="bob")  # re-writes the human
    assert [r["agent_id"] for r in storage.load_agents("h2")] == ["bob"]
    assert [r["agent_id"] for r in storage.load_agents("h1")] == ["bob"]
    StorageBackend(db_path=db, artifact_dir=tmp_path / "art")  # backfill is idempotent


def test_agent_details_cannot_change(storage):
    _write(storage, AI, "A")
    changed = Agent(agent_id="ai-1", agent_type=AgentType.AI, name="claude", model="other",
                    config=AI.config)
    with pytest.raises(ValueError, match="ai-1"):
        _write(storage, changed, "B")
    assert storage.load_agents("B") == []
    assert storage.load_agents("A")[0]["model"] == "claude-fable-5-2"
    for other in (
        Agent(agent_id="ai-1", agent_type=AgentType.HUMAN, name="claude", model=AI.model, config=AI.config),
        Agent(agent_id="ai-1", agent_type=AgentType.AI, name="x", model=AI.model, config=AI.config),
        Agent(agent_id="ai-1", agent_type=AgentType.AI, name="claude", model=AI.model, config={}),
    ):
        with pytest.raises(ValueError):
            _write(storage, other, "B")


def test_identical_agent_in_another_history_only_adds_a_link(storage):
    _write(storage, AI, "A")
    _write(storage, Agent(**{**AI.model_dump(), "username": "someone"}), "B")
    assert [r["agent_id"] for r in storage.load_agents("B")] == ["ai-1"]
    assert storage.load_agents("A")[0]["username"] is None  # the existing row is untouched


def test_old_human_row_with_null_details_is_the_same_agent(tmp_path):
    db = tmp_path / "old.db"
    _build_0_10_0_database(db)
    storage = StorageBackend(db_path=db, artifact_dir=tmp_path / "art")
    _write(storage, Agent(agent_id="bob", agent_type=AgentType.HUMAN, username="bob"), "h1")
