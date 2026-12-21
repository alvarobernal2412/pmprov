"""A write nobody waits for (`save_branch_async` and the like) that got no connection is kept and stored later."""
import threading
from types import SimpleNamespace

import tracker.storage as storage_module
from tracker.storage import DuckDBSQLiteBackend


def _backend(tmp_path):
    return DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")


def _no_connection(storage, monkeypatch, times):
    """The writer cannot open its connection the next *times* times (another process holds the file)."""
    begin, left = storage._begin_session, [times]

    def begin_session():
        if left[0]:
            left[0] -= 1
            raise RuntimeError("the database file is used by another process")
        begin()

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    return left


def _branch(name="b1"):
    return SimpleNamespace(branch_id=name, history_id="h", name=name, starts_at_state_id="s0")


def _branches(storage):
    con = storage._connect()
    try:
        return sorted(row[0] for row in con.execute("SELECT branch_id FROM analysis_branches").fetchall())
    finally:
        con.close()


def _settle_result(storage, seconds=20):
    out = []
    thread = threading.Thread(target=lambda: out.append(storage.settle()), daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive(), (out or [None])[0]


def _dropped(storage):
    """Waits until the writer has taken every task queued so far (a task of its own, which gets a connection)."""
    storage._executor.submit(lambda: None).result(20)


def test_a_branch_written_without_a_connection_is_stored_by_settle(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    notes, log = [], storage_module.log_storage_error
    monkeypatch.setattr(storage_module, "log_storage_error", lambda e, **ctx: notes.append(ctx.get("note")) or log(e, **ctx))
    left = _no_connection(storage, monkeypatch, times=1)

    storage.save_branch_async(_branch())

    assert _settle_result(storage) == (True, True)
    assert left == [0] and "no connection: the write is kept for the next flush" in notes
    assert _branches(storage) == ["b1"]
    assert storage._kept_writes == []


def test_settle_says_a_kept_write_is_not_stored_while_there_is_no_connection(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _no_connection(storage, monkeypatch, times=2)  # the write, then the flush `settle` asks for
    storage.save_branch_async(_branch())

    assert _settle_result(storage) == (True, False)
    assert len(storage._kept_writes) == 1

    assert _settle_result(storage) == (True, True)
    assert _branches(storage) == ["b1"]


def test_the_next_row_queued_stores_a_kept_write(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _no_connection(storage, monkeypatch, times=1)
    storage.save_branch_async(_branch("b1"))
    storage.save_branch_async(_branch("b2"))  # this one gets a connection
    _dropped(storage)
    assert _branches(storage) == ["b2"]

    storage.save_state_bindings_async("s1", {"x": "v1"})
    _dropped(storage)

    assert _branches(storage) == ["b1", "b2"]
    assert storage.load_state_bindings("s1") == {"x": "v1"}


def test_the_shutdown_stores_a_kept_write(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    left = _no_connection(storage, monkeypatch, times=1)
    storage.save_branch_async(_branch())
    _dropped(storage)
    assert left == [0] and _branches(storage) == []

    storage._executor.shutdown(wait=True)

    assert _branches(storage) == ["b1"]


def test_kept_writes_are_stored_in_the_order_they_were_asked_for(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _no_connection(storage, monkeypatch, times=2)
    first, second = _branch("b"), _branch("b")
    first.name, second.name = "first", "second"
    storage.save_branch_async(first)
    storage.save_branch_async(second)

    assert _settle_result(storage) == (True, True)
    con = storage._connect()
    try:
        assert con.execute("SELECT name FROM analysis_branches WHERE branch_id = 'b'").fetchall() == [("second",)]
    finally:
        con.close()


def test_a_kept_write_that_fails_with_a_connection_is_not_kept_again(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _no_connection(storage, monkeypatch, times=1)
    calls = []

    def write_branch(branch):
        calls.append(branch.branch_id)
        raise ValueError("not a branch")

    monkeypatch.setattr(storage, "_write_branch", write_branch)
    storage.save_branch_async(_branch())

    assert _settle_result(storage) == (True, True)
    assert calls == ["b1"] and storage._kept_writes == []
    storage.save_state_bindings_async("s1", {"x": "v1"})  # the writer goes on
    assert _settle_result(storage) == (True, True)
    assert calls == ["b1"] and storage.load_state_bindings("s1") == {"x": "v1"}


def test_a_write_someone_waits_for_is_not_kept(tmp_path, monkeypatch):
    storage = _backend(tmp_path)
    _no_connection(storage, monkeypatch, times=1)

    task = storage._executor.submit(storage._write_branch, _branch())

    assert isinstance(task.exception(20), RuntimeError)
    assert storage._kept_writes == []
    assert _settle_result(storage) == (True, True)
    assert _branches(storage) == []
