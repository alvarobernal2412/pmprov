"""`settle(timeout=)` returns False when the writer has not answered in time, and stores everything all the same."""
import threading
import time

from tracker.storage import DuckDBSQLiteBackend


def _backend(tmp_path):
    return DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")


def test_settle_with_a_timeout_returns_false_while_the_writer_is_busy(tmp_path):
    storage, go = _backend(tmp_path), threading.Event()
    try:
        storage._executor.submit(go.wait, 20)  # the writer is held
        storage.save_state_bindings_async("s1", {"x": "v1"})

        began = time.monotonic()
        assert storage.settle(timeout=0.2) is False
        assert time.monotonic() - began < 5
    finally:
        go.set()

    assert storage.settle(timeout=20) is True
    assert storage.load_state_bindings("s1") == {"x": "v1"}


def test_settle_with_a_timeout_returns_true_when_everything_is_stored_in_time(tmp_path):
    storage = _backend(tmp_path)
    storage.save_state_bindings_async("s1", {"x": "v1"})

    assert storage.settle(timeout=20) is True
    assert storage.load_state_bindings("s1") == {"x": "v1"}
    assert storage.settle(timeout=0) in (True, False)  # no time at all: it answers, either way
    assert storage.settle() is True


def test_settle_with_a_timeout_covers_the_flush_it_waits_for_again(tmp_path):
    """The time is for the whole call, also when settle waits a second time for rows written in batches."""
    storage, go = _backend(tmp_path), threading.Event()
    try:
        storage._queue_rows("state_bindings", [(f"s{i}", "x", f"v{i}") for i in range(storage._FLUSH_ROWS + 10)])
        storage._executor.submit(go.wait, 20)  # behind the first flush, in front of the second

        began = time.monotonic()
        assert storage.settle(timeout=0.3) is False
        assert time.monotonic() - began < 5
    finally:
        go.set()
    assert storage.settle() is True
