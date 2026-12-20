"""Queued rows that fail to go in are not lost in silence: the failure is logged with its table, and retried once."""
import logging

from tracker.storage import DuckDBSQLiteBackend


class _Flaky:
    """A connection whose inserts into *table* fail the first *failures* times."""

    def __init__(self, con, table, failures):
        self._con, self._table, self._failures = con, table, failures

    def execute(self, sql, *args):
        if f"INTO {self._table} " in sql and self._failures[0] > 0:
            self._failures[0] -= 1
            raise RuntimeError("database is locked")
        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._con, name)


def _storage(tmp_path, table, failures):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    connect, left = storage._connect, [failures]
    storage._connect = lambda read_only=False: _Flaky(connect(read_only), table, left)
    return storage


def test_a_mapping_row_that_fails_once_is_written_again(tmp_path):
    # the statement for the three rows fails, then the first of them on its own
    storage = _storage(tmp_path, "state_artifacts", failures=2)
    storage.save_state_artifacts_async("s1", {"a1": "v1", "a2": "v2", "a3": "v3"})
    storage.settle()

    assert storage.load_state_artifact_map("s1") == {"a1": "v1", "a2": "v2", "a3": "v3"}


def test_a_mapping_write_that_keeps_failing_is_logged_with_its_table(tmp_path, caplog):
    storage = _storage(tmp_path, "state_artifacts", failures=10**6)
    with caplog.at_level(logging.ERROR, logger="pmprov"):
        storage.save_state_artifacts_async("s1", {"a1": "v1"})
        storage.save_state_bindings_async("s1", {"x": "v1"})
        storage.settle()

    assert storage.load_state_artifact_map("s1") == {}
    assert storage.load_state_bindings("s1") == {"x": "v1"}  # the other tables are written
    lost = [r for r in caplog.records if getattr(r, "component", "") == "_flush_rows"]
    assert len(lost) == 1 and "state_artifacts" in lost[0].getMessage()
