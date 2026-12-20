"""The writer thread outlives a commit that fails, and `settle()` never waits forever on a writer that stopped."""
import threading

import pytest

from tracker.storage import _STOP, DuckDBSQLiteBackend


def _backend(tmp_path):
    return DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")


def _settles(storage, seconds=10) -> bool:
    """Whether `settle()` returns within *seconds* (it runs on a thread of its own, so a hang fails the test)."""
    thread = threading.Thread(target=storage.settle, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def test_a_commit_that_fails_once_fails_its_task_and_the_writer_goes_on(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    finish, failures = storage._after_task, [1]

    def commit_fails_once(succeeded):
        if succeeded and failures[0]:
            failures[0] -= 1
            raise RuntimeError("database is locked")
        finish(succeeded)

    monkeypatch.setattr(storage, "_after_task", commit_fails_once)
    task = storage._executor.submit(lambda: "written")
    with pytest.raises(RuntimeError, match="locked"):
        task.result(timeout=10)

    storage.save_state_bindings_async("s1", {"x": "v1"})
    assert _settles(storage), "settle() hung: the writer thread died"
    assert storage.load_state_bindings("s1") == {"x": "v1"}


def test_settle_returns_when_the_writer_has_stopped(tmp_path):
    storage = _backend(tmp_path)
    storage._executor._tasks.put(_STOP)
    storage._executor._thread.join(10)
    storage.save_state_bindings_async("s1", {"x": "v1"})

    assert _settles(storage)


def test_settle_inside_a_reading_block_returns(tmp_path):
    """On DuckDB the block holds the lock the writer needs: waiting there would never end."""
    storage = _backend(tmp_path)
    storage.save_state_bindings_async("s1", {"x": "v1"})

    def settle_while_reading():
        with storage.reading():
            storage.settle()

    thread = threading.Thread(target=settle_while_reading, daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert _settles(storage)


def test_settle_on_the_writer_thread_returns(tmp_path):
    storage = _backend(tmp_path)
    storage.save_state_bindings_async("s1", {"x": "v1"})

    storage._executor.submit(storage.settle).result(timeout=10)
    assert _settles(storage)


def test_settle_after_shutdown_returns_quietly(tmp_path):
    """At interpreter exit the executor is shut down; a checkout then must not raise from settle()."""
    storage = _backend(tmp_path)
    storage.save_state_bindings_async("s1", {"x": "v1"})
    storage._executor.shutdown(wait=True)

    storage.settle()
    assert storage.load_state_bindings("s1") == {"x": "v1"}  # shutdown drained what was queued
