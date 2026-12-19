"""`storage.reading()`: the reads one thread makes inside the block share one connection.

Every read opens a connection of its own (about 0.1 s on DuckDB). A caller that reads many small things in a row
(a view of the whole history, one read per state) wraps them in `reading()`.
"""
import threading

import pytest

import tracker.storage as storage_module
from tracker.runtime import RuntimeTracker
from tracker.storage import DuckDBSQLiteBackend


@pytest.fixture
def rt(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "prov.db", artifact_dir=tmp_path / "art")
    tracker = RuntimeTracker(storage=storage, session_id="t", history_name="reading")
    for i in range(6):
        tracker.trace_step(func=lambda n: None, func_name="note", raw_line=f"note({i})", args=[i], kwargs={}, targets=[])
    storage._executor.submit(lambda: None).result()
    return tracker


@pytest.fixture
def opened(monkeypatch):
    """The connections opened from now on, whichever backend is in use."""
    module = storage_module._duckdb if storage_module._BACKEND == "duckdb" else storage_module._sqlite3
    calls, connect = [], module.connect
    monkeypatch.setattr(module, "connect", lambda *a, **k: calls.append(threading.get_ident()) or connect(*a, **k))
    return calls


def _states(rt):
    return [s["state_id"] for s in rt.storage.load_graph(rt._history.history_id)["states"]]


def test_reads_inside_the_block_share_one_connection(rt, opened):
    states = _states(rt)
    plain = [rt.storage.load_state_detail(s) for s in states]
    outside = len(opened)

    with rt.storage.reading():
        inside = [rt.storage.load_state_detail(s) for s in states]

    assert inside == plain
    assert outside >= len(states) and len(opened) - outside == 1


def test_a_block_inside_a_block_is_the_same_block(rt, opened):
    with rt.storage.reading():
        with rt.storage.reading():
            rt.storage.load_graph(rt._history.history_id)
        rt.storage.load_graph(rt._history.history_id)

    assert len(opened) == 1


def test_the_store_is_free_again_after_the_block_also_when_it_raised(rt, opened):
    with pytest.raises(ValueError):
        with rt.storage.reading():
            raise ValueError("stop")

    done = threading.Event()
    reader = threading.Thread(target=lambda: (rt.storage.load_graph(rt._history.history_id), done.set()))
    reader.start()
    reader.join(timeout=10)
    assert done.is_set(), "another thread could not read after the block"
    rt.trace_step(func=lambda n: None, func_name="note", raw_line="note(99)", args=[99], kwargs={}, targets=[])
    rt.storage._executor.submit(lambda: None).result(timeout=30)
    assert len(_states(rt)) == 8  # the root state, the six of the fixture and this one


def test_another_thread_reads_once_the_block_is_over(rt):
    if storage_module._BACKEND != "duckdb":
        pytest.skip("SQLite connections do not exclude each other")
    inside, read = threading.Event(), threading.Event()

    def other():
        inside.wait(10)
        rt.storage.load_graph(rt._history.history_id)
        read.set()

    thread = threading.Thread(target=other)
    thread.start()
    with rt.storage.reading():
        inside.set()
        assert not read.wait(0.3), "the other thread read while the block held the connection"
    thread.join(timeout=10)
    assert read.is_set()


def test_the_block_is_one_threads_own(rt, opened):
    """Another thread's reads are not handed the block's connection: they wait for their own."""
    if storage_module._BACKEND != "duckdb":
        pytest.skip("SQLite connections do not exclude each other")
    me = threading.get_ident()
    thread = threading.Thread(target=lambda: rt.storage.load_graph(rt._history.history_id))
    with rt.storage.reading():
        thread.start()
        rt.storage.load_graph(rt._history.history_id)
    thread.join(timeout=10)

    assert opened.count(me) == 1 and len(opened) == 2
