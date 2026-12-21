"""A backlog larger than one flush whose commit fails: the flushes do not chain, `settle` returns, nothing is lost."""
import threading
import time

import pytest

import tracker.storage as storage_module
from tracker.storage import DuckDBSQLiteBackend


class _CommitFails:
    """The writer's session connection; its commit fails (SQLite: commit(), DuckDB: COMMIT) while *failing[0]*."""

    def __init__(self, con, failing):
        self._con, self._failing = con, failing

    def execute(self, sql, *args):
        if self._failing[0] and sql.strip().upper() == "COMMIT":
            raise RuntimeError("the disk is full")
        return self._con.execute(sql, *args)

    def commit(self):
        if self._failing[0]:
            raise RuntimeError("the disk is full")
        self._con.commit()

    def __getattr__(self, name):
        return getattr(self._con, name)


def _storage(tmp_path, monkeypatch):
    storage, failing = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a"), [False]
    begin = storage._begin_session

    def begin_session():
        begin()
        storage._session_con = _CommitFails(storage._session_con, failing)

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    return storage, failing


def _count(storage, table):
    con = storage._connect()
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def _settles(storage, seconds=20) -> bool:
    thread = threading.Thread(target=storage.settle, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def _bindings(count):
    return [(f"s{i}", "x", f"v{i}") for i in range(count)]


def test_a_backlog_whose_commit_keeps_failing_does_not_spin(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    flushes, flush = [], storage._flush_rows
    storage._flush_rows = lambda: flushes.append(1) or flush()
    failing[0] = True
    try:
        storage._queue_rows("state_bindings", _bindings(2 * storage._FLUSH_ROWS + 1000))
        settled = _settles(storage, seconds=10)
        time.sleep(0.5)
        spun = len(flushes)
    finally:
        failing[0] = False  # a spinning writer stops spinning, so the test process can end
    assert settled
    assert spun <= 3  # the first flush, and the one `settle` asks for
    assert _count(storage, "state_bindings") == 0

    assert _settles(storage)
    assert _count(storage, "state_bindings") == 2 * storage._FLUSH_ROWS + 1000


def _shut_down_behind(storage, gate, seconds=20) -> bool:
    """Shut the writer down while it is held at *gate*, then let it go; True when it ended in time."""
    storage._executor.shutdown(wait=False)
    gate.set()
    storage._executor._thread.join(seconds)
    return not storage._executor._thread.is_alive()


def test_a_shutdown_stores_a_backlog_larger_than_one_flush(tmp_path, monkeypatch):
    storage, _failing = _storage(tmp_path, monkeypatch)
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    storage._queue_rows("state_bindings", _bindings(2 * storage._FLUSH_ROWS + 1000))

    assert _shut_down_behind(storage, gate)
    assert _count(storage, "state_bindings") == 2 * storage._FLUSH_ROWS + 1000


def test_rows_queued_again_after_a_failed_commit_get_a_last_flush_at_shutdown(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    failing[0] = True
    storage._queue_rows("state_bindings", _bindings(10))
    assert _settles(storage)
    failing[0] = False

    storage._executor.shutdown(wait=True)
    assert _count(storage, "state_bindings") == 10


def test_a_shutdown_whose_commits_keep_failing_ends(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    failing[0] = True
    storage._queue_rows("state_bindings", _bindings(2 * storage._FLUSH_ROWS + 1000))

    assert _shut_down_behind(storage, gate)
    assert _count(storage, "state_bindings") == 0


def _active_state(storage):
    con = storage._connect()
    try:
        return con.execute("SELECT active_state_id FROM analysis_histories WHERE history_id = 'h'").fetchone()[0]
    finally:
        con.close()


def test_settle_asks_again_for_a_flush_of_only_an_active_state(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    con = storage._connect()
    try:
        con.execute("INSERT INTO analysis_histories VALUES ('h', 'n', 't', NULL)")
        getattr(con, "commit", lambda: None)()
    finally:
        con.close()
    failing[0] = True
    storage.update_history_active_state_async("h", "s1")
    assert _settles(storage)
    failing[0] = False

    assert _settles(storage)
    assert _active_state(storage) == "s1"


def test_a_shutdown_just_before_settle_asks_again_does_not_raise(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    failing[0] = True
    storage._queue_rows("state_bindings", _bindings(10))
    assert _settles(storage)  # the rows are queued again, with no flush to write them

    submit, refused = storage._executor.submit, []

    def shut_down(function, /, *args, **kwargs):
        if function == storage._flush_rows:  # the flush settle asks for again, not the task it waits for first
            refused.append(1)
            raise RuntimeError("cannot schedule new futures after shutdown")
        return submit(function, *args, **kwargs)

    monkeypatch.setattr(storage._executor, "submit", shut_down)  # shut down after settle looked
    assert storage.settle() is False
    assert refused == [1] and storage._flush_queued is False


def test_settle_waits_for_a_flush_another_thread_asked_for_while_it_waited(tmp_path, monkeypatch):
    """Rows queued again after a failed commit, then a row from another thread while settle waits: settle does not
    return before the flush that thread asked for has written them all."""
    storage, failing = _storage(tmp_path, monkeypatch)
    failing[0] = True
    storage._queue_rows("state_bindings", _bindings(10))
    assert _settle_result(storage) == (True, False)  # queued again, with no flush to write them
    failing[0] = False

    hold, flush = threading.Event(), storage._flush_rows
    monkeypatch.setattr(storage, "_flush_rows", lambda: (hold.wait(30), flush())[1])
    gate, out = threading.Event(), []
    try:
        storage._executor.submit(gate.wait, 30)  # the writer is held
        thread = threading.Thread(target=lambda: out.append(storage.settle()), daemon=True)
        thread.start()
        time.sleep(0.5)  # settle has looked at the flag and waits behind the gate
        storage._queue_rows("state_bindings", [("t", "x", "v")])  # a flush behind settle's task
        gate.set()
        thread.join(2)
        assert thread.is_alive() and out == [], "settle returned with rows still queued"
    finally:
        gate.set()
        hold.set()
    thread.join(20)
    assert out == [True]
    assert _count(storage, "state_bindings") == 11


def test_settle_says_whether_what_was_queued_is_stored(tmp_path, monkeypatch):
    storage, failing = _storage(tmp_path, monkeypatch)
    storage._queue_rows("state_bindings", _bindings(10))
    assert storage.settle() is True
    failing[0] = True
    storage._queue_rows("state_bindings", [("t", "x", "v")])
    assert storage.settle() is False
    failing[0] = False
    assert storage.settle() is True


def test_checkout_of_a_state_whose_writes_are_still_queued_says_so(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    from tracker import RuntimeTracker

    storage, failing = _storage(tmp_path, monkeypatch)
    rt = RuntimeTracker(storage, "s1")
    storage.settle()
    failing[0] = True
    rt.trace_step(func=lambda: pd.DataFrame({"v": [1]}), func_name="make_a", raw_line="a = make_a()",
                  args=[], kwargs={}, targets=["a"])
    with pytest.raises(ValueError, match="unknown state_id .*still queued"):
        rt.checkout(rt._current_state_id)
    failing[0] = False


def _settle_result(storage, seconds=20):
    """(whether `settle` returned within *seconds*, what it returned)."""
    out = []
    thread = threading.Thread(target=lambda: out.append(storage.settle()), daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive(), (out or [None])[0]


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


def test_rows_whose_flush_got_no_connection_stay_queued_and_settle_stores_them(tmp_path, monkeypatch):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    logged, log = [], storage_module.log_storage_error
    monkeypatch.setattr(storage_module, "log_storage_error",
                        lambda e, **ctx: logged.append(ctx.get("component")) or log(e, **ctx))
    left = _no_connection(storage, monkeypatch, times=1)
    storage._queue_rows("state_bindings", _bindings(1))

    assert _settle_result(storage) == (True, True)
    assert left == [0] and "_writer_main" in logged
    assert _count(storage, "state_bindings") == 1


def test_settle_returns_while_there_is_no_connection_and_a_later_row_stores_both(tmp_path, monkeypatch):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    _no_connection(storage, monkeypatch, times=2)  # the flush, then the one `settle` asks for
    storage._queue_rows("state_bindings", _bindings(1))
    assert _settle_result(storage) == (True, False)

    storage._queue_rows("state_bindings", [("t", "x", "v")])
    assert _settle_result(storage) == (True, True)
    assert _count(storage, "state_bindings") == 2


def test_rows_whose_flush_got_no_connection_are_stored_by_the_shutdown(tmp_path, monkeypatch):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    left = _no_connection(storage, monkeypatch, times=1)
    storage._queue_rows("state_bindings", _bindings(1))
    storage._executor.submit(_count, storage, "state_bindings").result(20)  # the flush has been dropped by now
    assert left == [0]

    storage._executor.shutdown(wait=True)
    assert _count(storage, "state_bindings") == 1


class _CommitHeldThenFails:
    """A commit (SQLite: commit(), DuckDB: COMMIT) that, while *state["fail"]*, waits at *state["at"]* until
    *state["go"]* is set and then fails."""

    def __init__(self, con, state):
        self._con, self._state = con, state

    def _hit(self):
        if self._state["fail"]:
            self._state["fail"] -= 1
            self._state["at"].set()
            self._state["go"].wait(10)
            raise RuntimeError("database is locked")

    def execute(self, sql, *args):
        if sql.strip().upper() == "COMMIT":
            self._hit()
        return self._con.execute(sql, *args)

    def commit(self):
        if storage_module._BACKEND == "sqlite":
            self._hit()
        self._con.commit()

    def __getattr__(self, name):
        return getattr(self._con, name)


def _held_commit(tmp_path, monkeypatch):
    """A backend whose next flush holds its commit (see _CommitHeldThenFails), and that flush's row."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    state = {"fail": 1, "at": threading.Event(), "go": threading.Event()}
    begin = storage._begin_session

    def begin_session():
        begin()
        storage._session_con = _CommitHeldThenFails(storage._session_con, state)

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    storage._queue_rows("state_bindings", _bindings(1))
    assert state["at"].wait(10)  # the flush took the row and is committing it
    return storage, state


def test_settle_called_while_the_flush_is_committing_asks_again_when_it_fails(tmp_path, monkeypatch):
    storage, state = _held_commit(tmp_path, monkeypatch)
    settling = []
    thread = threading.Thread(target=lambda: settling.append(storage.settle()), daemon=True)
    thread.start()
    time.sleep(0.3)  # settle looks while the queue is empty and no flush is queued
    state["go"].set()
    thread.join(20)

    assert settling == [True]
    assert _count(storage, "state_bindings") == 1


class _HeldPut:
    """The writer's task queue; putting the first flush waits at *at* until *go* is set."""

    def __init__(self, tasks, flush):
        self._tasks, self._flush = tasks, flush
        self.at, self.go = threading.Event(), threading.Event()

    def put(self, item):
        if item is not storage_module._STOP and item[1] == self._flush and not self.at.is_set():
            self.at.set()
            self.go.wait(10)
        self._tasks.put(item)

    def __getattr__(self, name):
        return getattr(self._tasks, name)


def test_a_flush_submitted_while_the_storage_shuts_down_is_not_lost(tmp_path):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    held = storage._executor._tasks = _HeldPut(storage._executor._tasks, storage._flush_rows)
    queueing = threading.Thread(target=storage._queue_rows, args=("state_bindings", _bindings(1)), daemon=True)
    queueing.start()
    assert held.at.wait(10)  # submit saw the writer open and is putting the flush
    closing = threading.Thread(target=storage._executor.shutdown, kwargs={"wait": False}, daemon=True)
    closing.start()
    time.sleep(0.3)  # the shutdown runs meanwhile, if nothing holds it back
    held.go.set()
    queueing.join(10)
    closing.join(10)
    storage._executor._thread.join(20)

    assert _count(storage, "state_bindings") == 1


def _notes(monkeypatch):
    """The notes of the storage errors logged from here on."""
    notes, log = [], storage_module.log_storage_error
    monkeypatch.setattr(storage_module, "log_storage_error",
                        lambda e, **ctx: notes.append(ctx.get("note")) or log(e, **ctx))
    return notes


def test_a_flush_that_fails_after_the_shutdown_began_gets_a_second_attempt(tmp_path, monkeypatch):
    storage, state = _held_commit(tmp_path, monkeypatch)
    storage._executor.shutdown(wait=False)  # while the flush is committing: nothing else is queued
    state["go"].set()
    storage._executor._thread.join(20)

    assert _count(storage, "state_bindings") == 1


def test_a_flush_not_stored_at_shutdown_does_not_say_it_is_queued_again(tmp_path, monkeypatch):
    storage, state = _held_commit(tmp_path, monkeypatch)
    state["fail"] = 1  # the second attempt fails as well
    notes = _notes(monkeypatch)
    storage._executor.shutdown(wait=False)
    state["go"].set()
    storage._executor._thread.join(20)

    flush_notes = [n for n in notes if n and "flush" in n]
    assert len(flush_notes) == 2
    assert "queued again" in flush_notes[0] and "queued again" not in flush_notes[1]
    assert _count(storage, "state_bindings") == 0


@pytest.mark.parametrize("queue_a_write", [
    lambda storage: storage._queue_rows("state_bindings", _bindings(1)),
    lambda storage: storage.update_history_active_state_async("h", "s1"),
    lambda storage: _queue_a_step(storage),
], ids=["rows", "active state", "step"])
def test_a_write_queued_after_the_shutdown_is_reported_unstored(tmp_path, queue_a_write):
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    storage._executor.shutdown(wait=True)
    with pytest.raises(RuntimeError):
        queue_a_write(storage)

    assert storage._flush_queued is False
    assert storage.settle() is False


def _queue_a_step(storage):
    with storage.queueing_step():
        storage._queue_rows("state_bindings", _bindings(1))


class _FailsAfterWrite:
    """Once a row of state_bindings was written on it, the next *state["commits"]* commits and the next
    *state["rollbacks"]* rollbacks fail (SQLite: commit() and rollback(); DuckDB: COMMIT and ROLLBACK, the
    statements). The counts are shared by every connection of the backend; *calls* lists what was asked."""

    def __init__(self, con, state):
        self._con, self._state, self._armed, self.calls = con, state, False, []

    def _end(self, kind):
        if not self._armed:
            return
        self.calls.append(kind)
        if self._state[kind + "s"]:
            self._state[kind + "s"] -= 1
            raise RuntimeError(f"the {kind} failed")

    def execute(self, sql, *args):
        statement = sql.strip().upper()
        if "INTO STATE_BINDINGS" in statement:
            self._armed = True
        if statement in ("COMMIT", "ROLLBACK"):
            self._end(statement.lower())
        return self._con.execute(sql, *args)

    def commit(self):
        if storage_module._BACKEND == "sqlite":
            self._end("commit")
        self._con.commit()

    def rollback(self):
        if storage_module._BACKEND == "sqlite":
            self._end("rollback")
        self._con.rollback()

    def __getattr__(self, name):
        return getattr(self._con, name)


def _fails_after_write(tmp_path, monkeypatch, commits=1, rollbacks=1):
    """A backend whose session connections are _FailsAfterWrite, and the list of them in the order opened."""
    storage = DuckDBSQLiteBackend(db_path=tmp_path / "p.db", artifact_dir=tmp_path / "a")
    state, opened = {"commits": commits, "rollbacks": rollbacks}, []
    begin = storage._begin_session

    def begin_session():
        begin()
        storage._session_con = _FailsAfterWrite(storage._session_con, state)
        opened.append(storage._session_con)

    monkeypatch.setattr(storage, "_begin_session", begin_session)
    return storage, opened


sqlite_only = pytest.mark.skipif(storage_module._BACKEND != "sqlite", reason="DuckDB commits no task at its end")


@sqlite_only
def test_a_connection_whose_rollback_failed_is_not_committed_on(tmp_path, monkeypatch):
    storage, opened = _fails_after_write(tmp_path, monkeypatch)
    storage._queue_rows("state_bindings", _bindings(1))
    assert storage.settle() is True  # the flush asked again for its rows, on a new connection

    assert opened[0].calls == ["commit", "rollback"]
    assert _count(storage, "state_bindings") == 1


def test_a_rollback_that_fails_ends_the_writers_session(tmp_path, monkeypatch):
    """Only the failed rollback can end it: the commit SQLite makes after each task would work again."""
    storage, opened = _fails_after_write(tmp_path, monkeypatch)
    gate = threading.Event()
    storage._executor.submit(gate.wait)  # the flush and the task after it run in one session, unless it ends
    storage._queue_rows("state_bindings", _bindings(10))
    after = storage._executor.submit(lambda: storage._session_con)
    gate.set()

    assert after.result(20) is not opened[0]
    assert opened[0].calls == ["commit", "rollback"]
    assert storage.settle() is True
    assert _count(storage, "state_bindings") == 10


def test_the_shutdown_drain_goes_on_on_a_new_connection_after_a_failed_rollback(tmp_path, monkeypatch):
    storage, opened = _fails_after_write(tmp_path, monkeypatch)
    used, commit_flush = [], storage._commit_flush
    monkeypatch.setattr(storage, "_commit_flush",
                        lambda *args, **kwargs: used.append(storage._session_con) or commit_flush(*args, **kwargs))
    gate = threading.Event()
    storage._executor.submit(gate.wait)
    storage._queue_rows("state_bindings", _bindings(2 * storage._FLUSH_ROWS + 1000))
    storage._executor.shutdown(wait=False)  # the backlog is written by the drain, three parts in one task
    gate.set()
    storage._executor._thread.join(20)

    assert len(used) == 3 and used[0] is opened[0]
    assert used[1] is not used[0] and used[2] is used[1]
    assert _count(storage, "state_bindings") == storage._FLUSH_ROWS + 1000  # the first part had its last attempt
