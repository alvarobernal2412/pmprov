import pytest
from tracker import storage as storage_module
from tracker.storage import DuckDBSQLiteBackend as StorageBackend

@pytest.fixture
def backend(tmp_path):
    return StorageBackend(db_path=tmp_path / "test.db", artifact_dir=tmp_path / "artifacts")

def _table_names(backend):
    # Through the backend's own connection: it waits for the writer, which may still hold the file. A second,
    # direct connection fails then ("file used by another process" on Windows with DuckDB).
    con = backend._connect(read_only=True)
    try:
        if storage_module._BACKEND == "duckdb":
            rows = con.execute("SHOW TABLES").fetchall()
        else:
            rows = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    finally:
        con.close()
    return {r[0] for r in rows}

def test_schema_creates_required_tables(backend):
    tables = _table_names(backend)
    required = {
        "analysis_histories", "analysis_branches", "analysis_states",
        "analysis_steps", "agents", "runtime_environments",
        "operations", "operation_types", "parameter_values",
        "artifacts", "artifact_states", "deltas",
        "pipelines", "pipeline_fragments",
    }
    assert required.issubset(tables), f"Missing tables: {required - tables}"

def test_no_nodes_or_edges_tables(backend):
    tables = _table_names(backend)
    assert "nodes" not in tables
    assert "edges" not in tables

def test_load_graph_returns_states_and_steps_keys(backend):
    graph = backend.load_graph()
    assert "states" in graph and "steps" in graph
    assert "nodes" not in graph and "edges" not in graph

