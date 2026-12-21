"""
Asynchronous provenance store — per-entity relational schema.

Backend selection (auto-detected at import time):
  - DuckDB  – preferred; handles Parquet natively and is OLAP-optimised.
  - SQLite  – fallback when DuckDB is not installed.

DataFrame artifacts are persisted as immutable Parquet snapshots on disk,
referenced by path from the metadata DB.
"""

from __future__ import annotations

import json
import pickle
import queue
import time
import uuid
import threading
import weakref
from contextlib import contextmanager
from concurrent.futures import Future
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from tracker.logger import log_storage_error
from tracker.storage_protocol import StorageBackend  # noqa: F401 — re-exported as the public type

try:
    import duckdb as _duckdb
    _BACKEND = "duckdb"
except ImportError:
    import sqlite3 as _sqlite3  # type: ignore[no-redef]
    _BACKEND = "sqlite"

# Serializes a DuckDB connection's full open-to-close lifetime across every
# DuckDBSQLiteBackend instance in this process. Locking only the connect()
# call (an earlier, insufficient attempt at this fix) still let two
# connections to the same file be simultaneously *open* on different
# threads, which DuckDB can reject outright (config mismatch) or, on
# Windows, fail with a file-in-use IOError even when configs match. Holding
# the lock for the whole lifetime, via _LockedConnection below, means only
# one connection to a given file is ever open at all — see
# tests/tracker/test_storage_concurrency.py.
_connect_lock = threading.Lock()


class _LockedConnection:
    """
    Transparent proxy around a DB connection that releases `_connect_lock`
    when `close()` is called. DuckDB's connection object doesn't allow
    attribute assignment (it's a C-extension type), so `close` can't be
    monkey-patched directly onto it — this wrapper exists instead.
    """

    __slots__ = ("_con", "_lock", "_released")

    def __init__(self, con, lock: threading.Lock) -> None:
        object.__setattr__(self, "_con", con)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "_released", False)

    def close(self) -> None:
        try:
            self._con.close()
        finally:
            if not self._released:
                self._lock.release()
                object.__setattr__(self, "_released", True)

    def __getattr__(self, name):
        return getattr(self._con, name)

    def __enter__(self):
        # Defined explicitly so `with self._connect() as con:` (no call site uses
        # this today) goes through this proxy's close() and releases the lock.
        # Without this, __getattr__ would delegate to the raw DuckDB connection's
        # __enter__/__exit__, silently unwrapping the proxy and leaking the lock.
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# Threads blocked waiting for `_connect_lock`. The writer checks it between tasks and lets go of the lock as
# soon as someone is waiting, so a read is never stuck behind a whole backlog of writes.
_readers_waiting = 0
_readers_waiting_lock = threading.Lock()


def _acquire_connect_lock() -> None:
    global _readers_waiting
    if _connect_lock.acquire(blocking=False):
        return
    with _readers_waiting_lock:
        _readers_waiting += 1
    try:
        _connect_lock.acquire()
    finally:
        with _readers_waiting_lock:
            _readers_waiting -= 1


class _SessionConnection:
    """
    The writer's open connection, handed to the write tasks it runs.

    Every `_write_*` method opens its own connection and closes it when done. While the writer thread runs a batch
    of tasks they all share one connection instead: `close()` and `commit()` do nothing here, the writer closes
    the connection (and commits, for SQLite) once the batch is over.
    """

    __slots__ = ("_con",)

    def __init__(self, con) -> None:
        object.__setattr__(self, "_con", con)

    def close(self) -> None:
        pass

    def commit(self) -> None:
        pass

    def __getattr__(self, name):
        return getattr(self._con, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# One writer session runs consecutive tasks on one connection for at most this long, so that a synchronous
# write waiting behind it (an annotation, a tag) is not delayed by a whole backlog.
_SESSION_SECONDS = 0.25
_STOP = object()


class _StrictWrites:
    """A connection `_insert_rows` writes on without retrying row by row: the first statement that fails raises.

    Inside a DuckDB transaction a failed statement aborts it, so every later statement fails as well; trying each
    row then only logs an error per row before the flush is written again outside the transaction.
    """

    __slots__ = ("_inner",)

    def __init__(self, con) -> None:
        object.__setattr__(self, "_inner", con)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _nothing() -> None:
    """The task `DuckDBSQLiteBackend.settle` waits for. It needs no connection, so the writer opens none for it."""


def _run_task(item, finish=None) -> bool:
    """Run one queued task. *finish(succeeded)* commits or rolls back its writes before its future resolves, so a
    commit that fails fails the task. False when finishing failed: the session's connection is not used again."""
    future, function, args, kwargs = item
    if not future.set_running_or_notify_cancel():
        return True
    try:
        result = function(*args, **kwargs)
    except BaseException as exc:  # stored on the future, like ThreadPoolExecutor does
        future.set_exception(exc)
        return _finish(finish, False)
    if not _finish(finish, True, future):
        return False
    future.set_result(result)
    return True


def _finish(finish, succeeded: bool, future: Optional[Future] = None) -> bool:
    """Commit (or roll back) a task's writes; a failure is logged, and set on *future* when given."""
    if finish is None:
        return True
    try:
        finish(succeeded)
        return True
    except Exception as exc:
        log_storage_error(exc, component="_writer_main", note="the task's writes could not be committed")
        if future is not None:
            future.set_exception(exc)
        try:
            finish(False)
        except Exception:
            pass
        return False


def _writer_main(tasks: "queue.SimpleQueue", backend_ref) -> None:
    """The writer thread: run queued tasks in sessions that share one connection until told to stop."""
    while True:
        item = tasks.get()
        if item is _STOP:
            return
        backend = backend_ref()
        if backend is None:  # the backend was collected with work still queued; nothing can run it
            item[0].set_exception(RuntimeError("storage backend was closed"))
            continue
        if item[1] is _nothing:  # everything queued before it is stored; no connection (about 0.1 s) for that
            del backend
            _run_task(item)
            continue
        stop = False
        try:
            backend._begin_session()
        except BaseException as exc:
            backend._not_run(item, exc)
            del backend
            continue
        began = time.monotonic()
        try:
            while True:
                if not _run_task(item, backend._after_task) or backend._session_spoiled:
                    break  # a commit (or a rollback) failed: the next task gets a fresh connection
                if _readers_waiting or time.monotonic() - began > _SESSION_SECONDS:
                    break
                try:
                    item = tasks.get_nowait()
                except queue.Empty:
                    break
                if item is _STOP:
                    stop = True
                    break
        finally:
            try:
                backend._end_session()
            except Exception as exc:  # the writer must outlive a connection that does not close
                log_storage_error(exc, component="_writer_main", note="closing the session failed")
            del backend
        if stop:
            return
        # a reader that was waiting for the lock gets it before the writer takes it again
        deadline = time.monotonic() + 0.05
        while _readers_waiting and time.monotonic() < deadline:
            time.sleep(0.0005)


class _Unawaited:
    """A write whose caller does not wait for it (`save_branch_async` and the like), as the writer's task. Nobody
    reads its future, so when the writer gets no connection for it the backend keeps it for the next flush
    (see `_not_run`) rather than drop it."""

    def __init__(self, function) -> None:
        self.function = function
        self.__name__ = getattr(function, "__name__", repr(function))

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)


class _WriteExecutor:
    """The part of `ThreadPoolExecutor` the callers use (`submit`), over the single writer thread."""

    def __init__(self, backend) -> None:
        self._tasks: "queue.SimpleQueue" = queue.SimpleQueue()
        self._closed = False
        # Held while a task is checked and put, and while shutting down: a task submitted as the executor shuts
        # down is either refused or put before _STOP, never behind it where nothing would run it.
        self._lock = threading.Lock()
        self._backend = weakref.ref(backend)
        self._thread = threading.Thread(
            target=_writer_main, args=(self._tasks, self._backend), name="provtrack-io_0"
        )
        self._thread.start()
        # an idle writer exits when its backend is collected, and one with work left drains it at interpreter exit
        weakref.finalize(backend, self._tasks.put, _STOP)
        threading._register_atexit(self.shutdown)

    def alive(self) -> bool:
        return self._thread.is_alive()

    def submit(self, function, /, *args, **kwargs) -> Future:
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._tasks.put((future, function, args, kwargs))
        return future

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                backend = self._backend()
                if backend is not None:  # rows queued again after a failed commit, with no flush queued: a last one
                    with backend._pending_lock:
                        last = backend._backlog() and not backend._flush_queued
                        backend._flush_queued = backend._flush_queued or last
                    if last:
                        self._tasks.put((Future(), backend._flush_rows, (), {}))
                    del backend
                self._tasks.put(_STOP)
        if wait and self._thread is not threading.current_thread():
            self._thread.join()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _p(*args):
    return list(args) if _BACKEND == "duckdb" else tuple(args)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _commit(con) -> None:
    if hasattr(con, "commit"):
        con.commit()


# ------------------------------------------------------------------
# DDL — 15 per-entity tables
# ------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS analysis_histories (history_id VARCHAR PRIMARY KEY, name VARCHAR, created_at VARCHAR NOT NULL, active_state_id VARCHAR);
CREATE TABLE IF NOT EXISTS analysis_branches (branch_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, name VARCHAR NOT NULL, starts_at_state_id VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS analysis_states (state_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, branch_id VARCHAR NOT NULL, produced_by_step_id VARCHAR, derived_from_state_id VARCHAR, timestamp VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS agents (agent_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, agent_type VARCHAR NOT NULL, username VARCHAR, name VARCHAR, model VARCHAR, config VARCHAR);
CREATE TABLE IF NOT EXISTS runtime_environments (env_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, tool_version VARCHAR NOT NULL, library_versions VARCHAR NOT NULL, runtime VARCHAR);
CREATE TABLE IF NOT EXISTS operation_types (type_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS history_agents (history_id VARCHAR NOT NULL, agent_id VARCHAR NOT NULL, PRIMARY KEY (history_id, agent_id));
CREATE TABLE IF NOT EXISTS operations (operation_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, operation_type_id VARCHAR NOT NULL, step_category_id VARCHAR);
CREATE TABLE IF NOT EXISTS analysis_steps (step_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, input_state_id VARCHAR NOT NULL, output_state_id VARCHAR NOT NULL, agent_id VARCHAR NOT NULL, env_id VARCHAR NOT NULL, operation_id VARCHAR NOT NULL, func_name VARCHAR NOT NULL, raw_line VARCHAR, param_fingerprint VARCHAR, timestamp VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS parameter_values (pv_id VARCHAR PRIMARY KEY, step_id VARCHAR NOT NULL, param_id VARCHAR NOT NULL, value_type VARCHAR NOT NULL, value_json VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS artifacts (artifact_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, name VARCHAR NOT NULL, artifact_type VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS artifact_states (artifact_state_id VARCHAR PRIMARY KEY, artifact_id VARCHAR NOT NULL, analysis_state_id VARCHAR NOT NULL, mime_type VARCHAR NOT NULL, checksum VARCHAR NOT NULL, content_ref VARCHAR NOT NULL, size_bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS deltas (delta_id VARCHAR PRIMARY KEY, step_id VARCHAR NOT NULL, kind VARCHAR NOT NULL, mutation_type VARCHAR, modification_type VARCHAR, rows_delta INTEGER, columns_added VARCHAR, columns_removed VARCHAR, dtype_changes VARCHAR);
CREATE TABLE IF NOT EXISTS pipelines (pipeline_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, name VARCHAR NOT NULL, created_at VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS pipeline_fragments (fragment_id VARCHAR PRIMARY KEY, pipeline_id VARCHAR NOT NULL, step_ids VARCHAR NOT NULL, position INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS step_categories (category_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS pruned_views (view_id VARCHAR PRIMARY KEY, history_id VARCHAR NOT NULL, name VARCHAR NOT NULL, created_at VARCHAR NOT NULL, config_json VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS annotations (annotation_id VARCHAR PRIMARY KEY, text VARCHAR NOT NULL, agent_id VARCHAR NOT NULL, created_at VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS annotation_targets (annotation_id VARCHAR NOT NULL, target_type VARCHAR NOT NULL, target_id VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS state_bindings (state_id VARCHAR NOT NULL, name VARCHAR NOT NULL, artifact_state_id VARCHAR NOT NULL, PRIMARY KEY (state_id, name));
CREATE TABLE IF NOT EXISTS state_artifacts (state_id VARCHAR NOT NULL, artifact_id VARCHAR NOT NULL, artifact_state_id VARCHAR NOT NULL, PRIMARY KEY (state_id, artifact_id));
CREATE TABLE IF NOT EXISTS tags (tag_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS tag_assignments (assignment_id VARCHAR PRIMARY KEY, tag_id VARCHAR NOT NULL, target_type VARCHAR NOT NULL, target_id VARCHAR NOT NULL, created_at VARCHAR NOT NULL);
"""


def _parquet_would_change_dtypes(df: Any) -> bool:
    """True when a Parquet round trip would not give back *df* exactly.

    An object column holding only bools, ints or floats comes back as
    bool/int64/float64; the exact frame is kept as a pickle instead.
    """
    try:
        import pandas as pd
        return any(
            df[c].dtype == object
            and pd.api.types.infer_dtype(df[c], skipna=True) in ("boolean", "integer", "floating", "mixed-integer-float", "complex")
            for c in df.columns
        )
    except Exception:
        return False


class DuckDBSQLiteBackend:
    """
    Concrete StorageBackend implementation over DuckDB / SQLite + Parquet.

    All DB writes are serialised through a single background thread so the
    notebook's execution thread is never blocked by I/O.

    Satisfies the StorageBackend protocol — pass this wherever StorageBackend
    is accepted. To swap to a different DB, implement StorageBackend instead.
    """

    def __init__(
        self,
        db_path: str | Path = "provenance.db",
        artifact_dir: str | Path = "artifacts",
    ) -> None:
        self.db_path = Path(db_path)
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # The writer's open connection while it runs a batch of tasks (see _begin_session).
        self._session_con = None
        self._session_thread: int | None = None
        # A rollback on the session's connection failed: the writer ends the session after the task (_roll_back).
        self._session_spoiled = False
        # The connection a thread's reads share while it is inside `reading()`, by thread id.
        self._reading: dict[int, Any] = {}
        # Rows waiting to be written, in the order queued: (rows per table, whole). A step's rows are one whole
        # entry that a flush never splits (see queueing_step); other rows may be written in parts.
        self._pending_rows: list[tuple[dict[str, list], bool]] = []
        # Rows of the step being queued (see queueing_step), and how many steps are open.
        self._step_rows: dict[str, list] = {}
        self._steps_open = 0
        self._pending_lock = threading.Lock()
        self._flush_queued = False
        # The active state last asked for per history, waiting to be written with those rows.
        self._pending_active: dict[str, str] = {}
        # Unawaited writes (function, args, kwargs) the writer got no connection for; the next flush runs them.
        self._kept_writes: list[tuple] = []
        # Rows of the operation tables that are stored already: every step names its operation again.
        self._written_rows: set[tuple] = set()
        # Single writer thread serialises all writes to the same DB file; consecutive tasks share one connection.
        self._executor = _WriteExecutor(self)
        # Block until schema is ready before accepting any async writes.
        self._executor.submit(self._init_schema).result()

    # ------------------------------------------------------------------
    # Internal connection helper
    # ------------------------------------------------------------------

    def _connect(self, read_only: bool = False):
        # `read_only` is accepted (not removed) so every existing call site keeps
        # working unchanged, but DuckDB always connects with a uniform config —
        # see _connect_lock's docstring-comment above for why. Every caller
        # already does `con = self._connect(...); try: ...; finally: con.close()`,
        # so wrapping the connection to release the lock on close() requires no
        # changes at any of those call sites.
        del read_only
        if self._session_con is not None and threading.get_ident() == self._session_thread:
            return _SessionConnection(self._session_con)  # a write task: share the writer's connection
        shared = self._reading.get(threading.get_ident())
        if shared is not None:
            return _SessionConnection(shared)  # inside reading(): share the block's connection
        if _BACKEND == "duckdb":
            _acquire_connect_lock()
            try:
                con = _duckdb.connect(str(self.db_path))
            except Exception:
                # Release immediately on a failed connect — otherwise every
                # later _connect() call deadlocks forever, since nothing else
                # will ever release a lock acquired for a connection that was
                # never actually created.
                _connect_lock.release()
                raise
            return _LockedConnection(con, _connect_lock)
        return _sqlite3.connect(str(self.db_path))

    @contextmanager
    def reading(self):
        """One connection for every read the calling thread makes inside the block.

        Each read otherwise opens (and closes) a connection of its own, about 0.1 s on DuckDB, so a caller that
        reads many small things in a row (one read per state of a history) pays that every time:

            with storage.reading():
                details = [storage.load_state_detail(s) for s in states]

        For reads only, and for a short burst. On DuckDB the block holds the process-wide connection lock, so the
        writer thread and every other thread's reads wait until it ends. Never wait for a write inside it (an
        annotation, a tag, `_executor.submit(...).result()`): the writer needs the lock the block holds, and both
        would wait forever. A block inside a block, or inside a write task, is the outer one.
        """
        me = threading.get_ident()
        if me in self._reading or (self._session_con is not None and me == self._session_thread):
            yield
            return
        con = self._connect()
        self._reading[me] = con
        try:
            yield
        finally:
            del self._reading[me]
            con.close()

    def settle(self, timeout: Optional[float] = None) -> bool:
        """Block until every write queued so far is stored. False when it returns with writes still queued.

        *timeout* (seconds): wait no longer than that. False when the time is up before the writer has answered;
        the writes stay queued and are stored as before, and nothing is logged.

        Waits also for the rows that are written in batches: a flush writes a part of them and queues the next
        flush behind whatever was submitted meanwhile, so waiting for one task of one's own is not enough. Opens
        no connection. Never call it inside `reading()`: the writer needs the lock the block holds.

        Rows queued again by a flush whose commit failed wait for the next flush: `settle` asks for one, once per
        call, so a commit that keeps failing makes it return (the failure is logged) rather than wait forever.
        It then logs that rows are still queued and returns False; readers do not see them yet.
        """
        if self._executor._closed:  # shut down (interpreter exit): what was queued is drained by the shutdown
            return self._nothing_left()
        me = threading.get_ident()
        if (_BACKEND == "duckdb" and me in self._reading) or me == self._executor._thread.ident:
            # the writer needs the lock this block holds, or is the caller itself: waiting would never end
            log_storage_error(RuntimeError("settle() inside reading() or on the writer thread"),
                              component="settle", note="returned without waiting")
            return False
        retried = False
        deadline = None if timeout is None else time.monotonic() + max(timeout, 0.0)
        while True:
            # Read before waiting: a flush clears the flag when it starts, not when it has stored its rows, so a
            # flag read afterwards cannot tell that the last flush is still writing. With none queued, the one
            # that may be running was dequeued before the task submitted below, which therefore runs after it.
            with self._pending_lock:
                queued = self._flush_queued
            try:
                done = self._executor.submit(_nothing)
            except RuntimeError:  # shut down meanwhile
                return self._nothing_left()
            while True:
                wait = 1.0 if deadline is None else min(1.0, max(deadline - time.monotonic(), 0.0))
                try:
                    done.result(timeout=wait)
                    break
                except TimeoutError:
                    if deadline is not None and time.monotonic() >= deadline:
                        return False
                    if not self._executor.alive():  # nothing will ever store what is queued
                        log_storage_error(RuntimeError("the storage writer thread has stopped"),
                                          component="settle", note="queued writes are not stored")
                        return False
            if queued:
                continue
            # Decided after waiting, so that it also sees the rows of a flush that was running when settle began.
            with self._pending_lock:
                # A flush another thread asked for while this one waited: it is behind the task waited for, and it
                # writes what is queued (the rows of a failed commit among them), so it is waited for as well.
                behind = self._flush_queued
                retry = self._backlog() and not behind and not retried
                if retry:  # rows of a flush that failed to commit, queued again with no flush to write them
                    self._flush_queued = retried = True
            if behind:
                continue
            if not retry:
                return self._nothing_left()
            try:
                self._executor.submit(self._flush_rows)
            except RuntimeError:  # shut down meanwhile: no flush was queued for them, the flag must not say so
                with self._pending_lock:
                    self._flush_queued = False
                return self._nothing_left()

    def _backlog(self) -> bool:
        """Whether anything waits for a flush: rows, an active state, or a kept write. Called with _pending_lock held."""
        return bool(self._pending_rows or self._pending_active or self._kept_writes)

    def _nothing_left(self) -> bool:
        """True unless rows are queued with no flush to write them (their commit failed); then says so, once."""
        with self._pending_lock:
            left = self._backlog() and not self._flush_queued
        if left:
            log_storage_error(RuntimeError("writes are still queued: their commit failed, or the writer got no connection"),
                              component="settle",
                              note="returned before they were stored")
        return not left

    # ------------------------------------------------------------------
    # Writer sessions
    # ------------------------------------------------------------------

    def _begin_session(self) -> None:
        """Open the connection the writer's next tasks share. DuckDB: holds `_connect_lock` until `_end_session`."""
        if _BACKEND == "duckdb":
            _connect_lock.acquire()
            try:
                con = _duckdb.connect(str(self.db_path))
            except Exception:
                _connect_lock.release()
                raise
        else:
            con = _sqlite3.connect(str(self.db_path))
        self._session_con = con
        self._session_thread = threading.get_ident()
        self._session_spoiled = False

    def _not_run(self, item, exc: BaseException) -> None:
        """The writer could not open a connection for the task *item* (another process holds the file, say): it
        does not run. Logged; its future gets the error. A flush leaves its rows queued and the flag cleared, so
        the next row queued, `settle` or the shutdown asks for another flush."""
        future, function = item[0], item[1]
        # After the shutdown no flush follows that could run a kept write (this task was queued before it).
        kept = isinstance(function, _Unawaited) and not self._executor._closed
        log_storage_error(exc, component="_writer_main",
                          note="no connection: the write is kept for the next flush" if kept
                          else "no connection: the task did not run",
                          task=getattr(function, "__name__", repr(function)))
        if function == self._flush_rows:
            with self._pending_lock:
                self._flush_queued = False
        elif kept:  # nobody waits for it: the next row queued, `settle` or the shutdown asks for the flush that runs it
            with self._pending_lock:
                self._kept_writes.append((function.function, item[2], item[3]))
        if future.set_running_or_notify_cancel():
            future.set_exception(exc)

    def _after_task(self, succeeded: bool) -> None:
        """SQLite keeps a transaction open until told otherwise; each task keeps its own all-or-nothing outcome.
        Not on a connection whose rollback failed: what it would commit is not known (the session ends after)."""
        if _BACKEND == "sqlite" and self._session_con is not None and not self._session_spoiled:
            (self._session_con.commit if succeeded else self._session_con.rollback)()

    def _end_session(self) -> None:
        con, self._session_con, self._session_thread = self._session_con, None, None
        try:
            if con is not None:
                con.close()
        finally:
            if _BACKEND == "duckdb":
                _connect_lock.release()

    @staticmethod
    def _insert_rows(con, table: str, width: int, rows: list) -> None:
        """INSERT OR REPLACE *rows* with multi-row statements; a statement that fails is retried row by row.

        One bad row must not lose the others it was batched with, so a chunk that fails goes in again one row at
        a time, the failures are logged and the first error is raised at the end. On a `_StrictWrites` connection
        (a DuckDB flush's transaction, which the failed statement aborted) the first error is raised at once.
        """
        if not rows:
            return
        if DuckDBSQLiteBackend._insert_table(con, table, width, rows):
            return
        per_statement = max(1, 900 // width)
        marks = "(" + ",".join("?" * width) + ")"
        first_error: Exception | None = None
        for start in range(0, len(rows), per_statement):
            chunk = rows[start:start + per_statement]
            try:
                con.execute(
                    f"INSERT OR REPLACE INTO {table} VALUES " + ",".join([marks] * len(chunk)),
                    _p(*[value for row in chunk for value in row]),
                )
                continue
            except Exception:
                if isinstance(con, _StrictWrites):
                    raise
            for row in chunk:
                try:
                    con.execute(f"INSERT OR REPLACE INTO {table} VALUES {marks}", _p(*row))
                except Exception as e:
                    log_storage_error(e, component=f"_insert_rows({table})", row=str(row[0]))
                    first_error = first_error or e
        if first_error is not None:
            raise first_error

    @staticmethod
    def _insert_new_rows(con, table: str, width: int, rows: list) -> bool:
        """INSERT *rows*, which are expected to be new, in the order given. False when nothing was written.

        DuckDB stores the rows of a multi-row INSERT OR REPLACE in an order of its own; a plain INSERT keeps
        theirs, so the steps of a history stay stored in the order they were recorded, as when each was a
        statement. A row that exists already makes the statement fail and write nothing: the caller then
        writes the rows with INSERT OR REPLACE.
        """
        marks = "(" + ",".join("?" * width) + ")"
        try:
            con.execute(f"INSERT INTO {table} VALUES " + ",".join([marks] * len(rows)),
                        _p(*[value for row in rows for value in row]))
            return True
        except Exception:
            return False

    # From this many rows on, DuckDB gets them as one table (see _insert_table).
    _TABLE_ROWS = 32

    @staticmethod
    def _insert_table(con, table: str, width: int, rows: list) -> bool:
        """DuckDB: INSERT OR REPLACE *rows* as one registered table. False when they were not written this way.

        A statement of bound values costs DuckDB about 0.2 ms a row; rows handed over as a table cost a few
        milliseconds whatever their number. A step queues a row for every artifact it left untouched, so the
        writer spends most of its time here. The rows written are the same. The statement is all or nothing:
        when it fails (or the rows do not make a table) nothing was written, and the caller writes them with
        bound values as before.
        """
        if _BACKEND != "duckdb" or len(rows) < DuckDBSQLiteBackend._TABLE_ROWS:
            return False
        try:
            import pandas as pd
            frame = pd.DataFrame([list(row) for row in rows], columns=[f"c{i}" for i in range(width)], dtype=object)
            con.register("pmprov_queued_rows", frame)
            try:
                con.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM pmprov_queued_rows")
            finally:
                con.unregister("pmprov_queued_rows")
            return True
        except Exception:
            return False

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            for stmt in _DDL.strip().split(";"):
                stmt = stmt.strip()
                if stmt:
                    con.execute(stmt)
            _commit(con)
            # Migration: add step_category_id column to operations if absent
            try:
                con.execute("ALTER TABLE operations ADD COLUMN step_category_id VARCHAR")
                _commit(con)
            except Exception:
                pass
            # Migration: add name, model and config columns to agents if absent
            existing = {row[1] for row in con.execute("PRAGMA table_info('agents')").fetchall()}
            for column in ("name", "model", "config"):
                if column not in existing:
                    con.execute(f"ALTER TABLE agents ADD COLUMN {column} VARCHAR")
                    _commit(con)
            # Backfill the history->agent links of databases written before the link table
            # (idempotent). Annotations are not tied to a history cheaply, so they add no links.
            for source in ("analysis_steps", "agents"):
                con.execute(
                    "INSERT OR IGNORE INTO history_agents "
                    f"SELECT DISTINCT history_id, agent_id FROM {source}"
                )
            _commit(con)
        finally:
            con.close()

    # ------------------------------------------------------------------
    # Public async save API
    # ------------------------------------------------------------------

    def save_history_async(self, history) -> None:
        self._executor.submit(_Unawaited(self._write_history), history)

    def save_branch_async(self, branch) -> None:
        self._executor.submit(_Unawaited(self._write_branch), branch)

    def save_state_async(self, state) -> None:
        self._queue_rows("analysis_states", [(
            state.state_id, state.history_id, state.branch_id, state.produced_by_step_id or "",
            state.derived_from_state_id or "", _now())])

    def save_step_async(self, step, func_name, raw_line, param_fingerprint, history_id) -> None:
        self._queue_rows("analysis_steps", [(
            step.step_id, history_id, step.input_state_id, step.output_state_id, step.agent_id, step.env_id,
            step.operation_id, func_name, raw_line or "", param_fingerprint or "", _now())])

    def save_operation_async(self, op, op_type, step_category=None) -> None:
        if step_category is not None:
            self._queue_rows("step_categories", [(step_category.category_id, step_category.name)])
        self._queue_rows("operation_types", [(op_type.type_id, op_type.name)])
        self._queue_rows("operations", [(op.operation_id, op.name, op.operation_type_id,
                                         getattr(op, "step_category_id", None))])

    def save_agent_async(self, agent, history_id) -> None:
        self._executor.submit(_Unawaited(self._write_agent), agent, history_id)

    def save_env_async(self, env, history_id) -> None:
        self._executor.submit(_Unawaited(self._write_env), env, history_id)

    def save_param_values_async(self, pvs: list) -> None:
        self._queue_rows("parameter_values", [
            (pv["parameter_value_id"], pv["step_id"], pv.get("parameter_id", ""), pv["value_type"],
             json.dumps(pv, default=str))
            for pv in pvs
        ])

    # Tables whose rows are queued and written together, in the order they are written, with their column count.
    _BULK_TABLES = (("step_categories", 2), ("operation_types", 2), ("operations", 4), ("analysis_states", 6),
                    ("analysis_steps", 11), ("deltas", 9), ("artifacts", 4), ("artifact_states", 7),
                    ("state_bindings", 3), ("state_artifacts", 3), ("parameter_values", 5))
    # Their rows are new and are stored in the order they were queued (see _insert_new_rows).
    _ORDERED_TABLES = ("analysis_states", "analysis_steps", "deltas")
    # Their rows say the same at every step; one that is stored is not written again (see _written_rows).
    _REPEATED_TABLES = ("step_categories", "operation_types", "operations")

    def _queue_rows(self, table: str, rows: list) -> None:
        """Queue *rows* for *table*; one queued task writes everything that has piled up for the bulk tables.

        A step records an artifact state, a binding and a parameter value per variable, which adds up to tens of
        thousands of rows. One task and one statement for each of them made the queue take an hour to drain.
        A step's own rows (its state, the step, its operation, its delta) wait here too: a statement and a
        commit for each cost the writer about 25 ms a step.
        """
        with self._pending_lock:
            if table in self._REPEATED_TABLES:
                rows = [row for row in rows if (table, *row) not in self._written_rows]
                if not rows:
                    return
            if self._steps_open:
                self._step_rows.setdefault(table, []).extend(rows)
                return
            if self._pending_rows and not self._pending_rows[-1][1]:
                self._pending_rows[-1][0].setdefault(table, []).extend(rows)
            else:
                self._pending_rows.append(({table: list(rows)}, False))
            if self._flush_queued:
                return
            self._flush_queued = True
        self._submit_flush()

    @contextmanager
    def queueing_step(self):
        """The rows queued inside the block (by any thread) are written by one flush, all or none of them.

        A step queues its state, its step, its artifact versions and its mapping rows one call at a time; a
        flush in between would store the state without its mapping, which a reader before `settle()` then reads
        through its own rows. Nothing queued inside the block is flushed before the block ends.

        A flush is one transaction (DuckDB: see _flush_rows; SQLite: the writer's task), so a flush stopped
        half-way stores none of it and one whose commit fails is queued again. When a statement of the flush fails,
        its rows are written statement by statement instead, and a row that still cannot be written is logged:
        then the step is stored without that row.
        """
        with self._pending_lock:
            self._steps_open += 1
        try:
            yield
        finally:
            submit = False
            with self._pending_lock:
                self._steps_open -= 1
                if not self._steps_open and self._step_rows:
                    self._pending_rows.append((self._step_rows, True))
                    self._step_rows = {}
                    submit = not self._flush_queued
                    self._flush_queued = True
            if submit:
                self._submit_flush()

    def _submit_flush(self) -> None:
        """Submit the flush the flag now says is queued. Refused after the shutdown: the flag is cleared again (the
        rows stay queued, and `settle` reports them) and the RuntimeError raised."""
        try:
            self._executor.submit(self._flush_rows)
        except RuntimeError:
            with self._pending_lock:
                self._flush_queued = False
            raise

    def _take_rows(self) -> dict[str, list]:
        """The rows the next flush writes, taken off the queue: at most _FLUSH_ROWS per table, but never a part of
        a step's rows (a step larger than that is taken whole, alone). Called with _pending_lock held."""
        taken: dict[str, list] = {}
        while self._pending_rows:
            rows, whole = self._pending_rows[0]
            if whole:
                if taken and any(len(taken.get(t, ())) + len(r) > self._FLUSH_ROWS for t, r in rows.items()):
                    break
                for table, part in rows.items():
                    taken.setdefault(table, []).extend(part)
                self._pending_rows.pop(0)
                continue
            for table in list(rows):
                room = max(self._FLUSH_ROWS - len(taken.get(table, ())), 0)
                if room:
                    taken.setdefault(table, []).extend(rows[table][:room])
                if rows[table][room:]:
                    rows[table] = rows[table][room:]
                else:
                    del rows[table]
            if rows:
                break
            self._pending_rows.pop(0)
        return taken

    # A flush writes at most this many rows per table (a step's rows excepted, see _take_rows), so one task stays
    # short enough for a read waiting for the connection to get its turn; what is left is written by the next
    # flush. As one table (see _insert_table) 4000 rows take DuckDB about 50 ms; smaller batches cost about 15 ms
    # each whatever their size.
    _FLUSH_ROWS = 4000

    def _flush_rows(self) -> None:
        # (rows, active states) not committed in their last attempt, after the shutdown: queued again, in front,
        # when this flush ends, where nothing writes them any more
        failed: list = []
        try:
            while True:
                if self._session_spoiled and not self._new_session_connection():
                    with self._pending_lock:  # the rest stays queued (logged), with no flush to write it
                        self._flush_queued = False
                    return
                self._run_kept_writes()
                with self._pending_lock:
                    last = self._executor._closed  # taken after the shutdown: these rows get no other attempt
                    pending = self._take_rows()
                    active, self._pending_active = self._pending_active, {}
                    # With rows left the flag stays set: this flush submits the next one once its own rows are
                    # committed. Submitted before, the next one would take these rows again when their commit
                    # fails, and so on.
                    more = bool(self._pending_rows)
                    self._flush_queued = more
                stored, again = False, False
                try:
                    stored = (not pending and not active) or self._commit_flush(pending, active, last=last)
                finally:  # not committed, or stopped by a BaseException
                    if not stored and last:
                        failed.append((pending, active))
                        if more:
                            with self._pending_lock:
                                self._flush_queued = False
                    elif not stored:
                        again = self._queue_again(pending, active, more)
                if again:  # shut down while they were written: they get the attempt rows queued before it get
                    continue
                if not more:
                    return
                if not self._executor._closed:
                    if not stored:  # nothing is submitted: the next row queued (or `settle`) asks again
                        return
                    try:
                        self._executor.submit(self._flush_rows)
                        return
                    except RuntimeError:
                        pass
                # Shut down: a flush submitted now would never run, so the rest is written here. What fails is
                # set aside until the end, so every part gets one attempt and the loop ends.
        finally:
            with self._pending_lock:
                self._pending_rows[0:0] = [(pending, True) for pending, _ in failed if pending]
                for _, active in failed:
                    for history_id, state_id in active.items():
                        self._pending_active.setdefault(history_id, state_id)

    def _run_kept_writes(self) -> None:
        """Run the unawaited writes the writer had no connection for (see `_not_run`), in the order they were
        submitted. This task has a connection, so one that fails now fails as it would have at first: logged by
        the write itself and not kept again."""
        with self._pending_lock:
            kept, self._kept_writes = self._kept_writes, []
        for function, args, kwargs in kept:
            try:
                function(*args, **kwargs)
            except Exception:
                pass

    def _new_session_connection(self) -> bool:
        """Replace the session's connection, whose rollback failed, for a flush that goes on writing (the drain
        at shutdown, which cannot leave the rest to a new session). False when no connection could be opened."""
        try:
            self._session_con.close()
        except Exception:
            pass
        try:
            self._session_con = (_duckdb.connect if _BACKEND == "duckdb" else _sqlite3.connect)(str(self.db_path))
        except Exception as e:
            log_storage_error(e, component="_flush_rows", note="no new connection; the rest stays queued")
            return False
        self._session_spoiled = False
        return True

    def _queue_again(self, pending: dict, active: dict, release: bool) -> bool:
        """Queue a flush's rows again, in front, as one whole; *release*: clear the flag this flush held.

        True when the storage was shut down meanwhile: the shutdown's last flush did not see these rows, so the
        caller writes them now. Under the executor's lock, so that a shutdown sees them or happened before.
        """
        with self._executor._lock, self._pending_lock:
            if pending:
                self._pending_rows.insert(0, (pending, True))
            for history_id, state_id in active.items():
                self._pending_active.setdefault(history_id, state_id)
            if release:
                self._flush_queued = False
            return self._executor._closed

    def _commit_flush(self, pending: dict, active: dict, *, last: bool = False) -> bool:
        """Write one flush's rows and commit them. False when they were not (logged): the caller queues them again.
        *last*: the storage is shut down, so these rows get no other attempt."""
        con = self._connect()
        in_transaction = False
        try:
            if _BACKEND == "duckdb":
                # One transaction, so that a flush stopped half-way (a kill, a crash) stores none of its rows. A
                # statement that fails aborts it, so the flush is then written again statement by statement, each
                # one on its own, as before (a failed row is retried, logged, and does not take the others along).
                try:
                    con.execute("BEGIN TRANSACTION")
                    in_transaction = True
                    written = self._write_flush(con, pending, active, strict=True)
                except Exception:
                    if in_transaction:
                        in_transaction = False
                        if not self._roll_back(con):
                            raise  # not on a connection in a state nobody knows: queued again
                    written = self._write_flush(con, pending, active, strict=False)
                else:
                    con.execute("COMMIT")
                    in_transaction = False
            else:  # SQLite: the statements of a task are one transaction already, committed below
                written = self._write_flush(con, pending, active, strict=False)
            # The real commit, here: on the writer's session connection `commit()` does nothing until the task
            # ends, and a commit that failed there would lose every row this flush took off the queue.
            getattr(con, "_con", con).commit()
        except BaseException as e:
            if _BACKEND != "duckdb" or in_transaction:  # DuckDB refuses a rollback with no transaction open
                self._roll_back(con)
            # Queued again, in front, as one whole: the next flush (the next row queued, or `settle`) writes them.
            # Nothing is submitted for them (see _flush_rows), so a commit that keeps failing does not spin.
            note = ("the flush was not committed and the storage is shut down; its rows are not stored" if last
                    else "the flush was not committed; its rows are queued again")
            log_storage_error(e, component="_flush_rows", note=note, rows=sum(len(r) for r in pending.values()))
            if not isinstance(e, Exception):  # stopped (a kill, an interrupt): stop the task too, as before
                raise
            return False
        finally:
            con.close()
        with self._pending_lock:
            self._written_rows.update(written)
        return True

    def _roll_back(self, con) -> bool:
        """Roll back a flush's writes. When that fails the connection is in a state nobody knows (a transaction
        may be left open), so the writer ends its session after this task and the next one opens a fresh one."""
        try:
            if _BACKEND == "duckdb":
                con.execute("ROLLBACK")
            else:
                getattr(con, "_con", con).rollback()
            return True
        except Exception as e:
            self._session_spoiled = True
            log_storage_error(e, component="_flush_rows", note="the rollback failed; the writer opens a new connection")
            return False

    def _write_flush(self, con, pending: dict, active: dict, *, strict: bool) -> list:
        """Write a flush's rows and active states on *con*; return the rows of the repeated tables it stored.

        *strict*: raise at the first statement that fails (inside a DuckDB transaction, which that statement
        aborts). Otherwise a chunk that fails is written again once, row by row, and what is still not written is
        logged with its table.
        """
        written: list = []
        for table, width in self._BULK_TABLES:
            rows = pending.get(table)
            if not rows:
                continue
            unique = list({row[:2] if table in ("state_bindings", "state_artifacts") else row[0]:
                           row for row in rows}.values())  # the last row queued for a key wins
            step = max(1, 900 // width if table in self._ORDERED_TABLES else len(unique))
            error, lost = None, set()
            for start in range(0, len(unique), step):
                chunk = unique[start:start + step]
                if strict:  # the first failure ends the attempt
                    if table in self._ORDERED_TABLES:
                        if not self._insert_new_rows(con, table, width, chunk):
                            raise RuntimeError(f"{table}: a queued row is stored already")
                    else:
                        self._insert_rows(_StrictWrites(con), table, width, chunk)  # raises at the first failure
                    continue
                for attempt in (1, 2):  # a chunk that failed goes in once more: a transient error may pass
                    try:
                        if attempt == 2 or table not in self._ORDERED_TABLES or \
                                not self._insert_new_rows(con, table, width, chunk):
                            self._insert_rows(con, table, width, chunk)  # logs each row that fails
                        break
                    except Exception as e:
                        if attempt == 2:
                            error = error or e
                            lost.update(chunk)
            if error is not None:  # a state whose mapping rows are lost reads from its own rows: say so
                log_storage_error(error, component="_flush_rows", table=table,
                                  note="rows not written, up to", rows=len(lost))
            if table in self._REPEATED_TABLES:
                written.extend((table, *row) for row in unique if row not in lost)
        for history_id, state_id in active.items():
            try:
                con.execute("UPDATE analysis_histories SET active_state_id=? WHERE history_id=?",
                            _p(state_id, history_id))
            except Exception as e:
                if strict:
                    raise
                log_storage_error(e, component="_update_history_active_state", history_id=history_id)
        return written

    def save_artifact_records_async(self, artifact, artifact_state, history_id) -> None:
        if artifact is not None:
            self._queue_rows("artifacts", [(artifact.artifact_id, history_id, artifact.name,
                                            artifact.artifact_type.value)])
        self._queue_rows("artifact_states", [(
            artifact_state.artifact_state_id, artifact_state.artifact_id, artifact_state.analysis_state_id,
            artifact_state.mime_type, artifact_state.checksum, artifact_state.content_ref,
            artifact_state.size_bytes)])

    def save_state_bindings_async(self, state_id: str, bindings: dict) -> None:
        self._queue_rows("state_bindings", [(state_id, name, artifact_state_id)
                                            for name, artifact_state_id in bindings.items()])

    def save_state_artifacts_async(self, state_id: str, mapping: dict) -> None:
        """Queue the version of each artifact (artifact id -> artifact state id) that *state_id* holds."""
        self._queue_rows("state_artifacts", [(state_id, artifact_id, artifact_state_id)
                                             for artifact_id, artifact_state_id in mapping.items()])

    def save_delta_async(self, delta: dict, step_id: str) -> None:
        self._queue_rows("deltas", [(
            str(uuid.uuid4()), step_id, delta.get("kind", "unknown"), delta.get("mutation_type", ""),
            delta.get("modification_type", ""), delta.get("rows_delta"),
            json.dumps(delta.get("columns_added", [])), json.dumps(delta.get("columns_removed", [])),
            json.dumps(delta.get("dtype_changes", {})))])

    def update_history_active_state_async(self, history_id: str, active_state_id: str) -> None:
        """The history's active state is written with the queued rows; only the last one asked for is."""
        with self._pending_lock:
            self._pending_active[history_id] = active_state_id
            if self._flush_queued:
                return
            self._flush_queued = True
        self._submit_flush()

    def save_pipeline_sync(self, pipeline_id: str, history_id: str, name: str) -> None:
        self._executor.submit(self._write_pipeline, pipeline_id, history_id, name).result()

    def save_fragment_sync(self, fragment_id: str, pipeline_id: str, step_ids: list, position: int) -> None:
        self._executor.submit(self._write_fragment, fragment_id, pipeline_id, step_ids, position).result()

    def save_pruned_view_sync(self, view_id: str, history_id: str, name: str, config: dict) -> None:
        self._executor.submit(self._write_pruned_view, view_id, history_id, name, config).result()

    def save_annotation_sync(self, annotation: Any, targets: list) -> None:
        self._executor.submit(self._write_annotation, annotation, targets).result()

    def save_tag_sync(self, name: str) -> str:
        return self._executor.submit(self._write_tag, name).result()

    def save_tag_assignment_sync(self, assignment: Any) -> None:
        self._executor.submit(self._write_tag_assignment, assignment).result()

    def remove_annotation_sync(self, annotation_id: str) -> None:
        self._executor.submit(self._delete_annotation, annotation_id).result()

    def update_annotation_sync(self, annotation_id: str, text: str) -> bool:
        return self._executor.submit(self._update_annotation, annotation_id, text).result()

    def remove_tag_assignment_sync(self, assignment_id: str) -> None:
        self._executor.submit(self._delete_tag_assignment, assignment_id).result()

    def materialize_curated_history(self, step_ids: list[str], name: str) -> str:
        """
        Clone the given ordered step_ids into a brand-new, independent
        AnalysisHistory. Used by RuntimeTracker.create_independent_history_from_state
        (FC-1, docs/claude/checklist.md) to package a "finding" as a self-contained,
        replayable history that never needs to query the source history again.

        Reuses the original operation_id values (operations/operation_types/
        step_categories have no history_id — they are global reference data) and the
        original artifact_states.content_ref file paths (no parquet duplication).
        Everything else (history, branch, states, steps, agents, environments,
        parameter values, deltas, artifact/artifact_state records) is cloned under a
        new history_id.

        Every copied state lists what its original listed, as versions that hold content (a stand-in of an
        older history is copied as the version it stands for), under one copied artifact per source artifact.
        A version created before the chain starts (by a step that is not copied) is kept at the clone's root
        state, the one place with no step: so the root is not empty when other artifacts existed before the
        chain's first step. Its own readers list them there (``load_state_artifacts``,
        ``load_output_artifact_state_id`` and ``load_artifact_lifecycle`` find them, with no producing step).

        Raises ValueError if step_ids is empty or any step_id is unknown.
        Returns the new history_id.

        Invariant (holds only when the source chain's first step has an artifact —
        no longer guaranteed unconditionally now that FC-3's snapshot_policy /
        snapshot_policy_for_type can disable snapshotting per function or
        OperationType): if the first step's output does have an artifact, the
        cloned history's first step's output artifact is directly loadable while
        its input (the fresh root state) has no artifact of the chain's own steps (it holds only
        versions made before the chain, see above) — consumers
        must load that first step's output rather than attempt to replay it from
        an empty input. If snapshotting was disabled for the entire source chain,
        the cloned history's first step has no artifact either, and it is not
        self-contained/loadable this way; callers should not assume the chain
        always starts at an artifact-bearing ancestor. See
        RuntimeTracker.create_independent_history_from_state, which rejects the
        no-artifact-anywhere-on-the-chain case explicitly so this method's own
        callers get a clear error instead of silently building a
        non-self-contained history.
        """
        if not step_ids:
            raise ValueError("step_ids must be non-empty")

        con = self._connect()
        try:
            new_history_id = str(uuid.uuid4())
            new_branch_id = str(uuid.uuid4())
            new_root_state_id = str(uuid.uuid4())

            con.execute("INSERT INTO analysis_histories VALUES (?,?,?,?)",
                        _p(new_history_id, name, _now(), ""))
            con.execute("INSERT INTO analysis_branches VALUES (?,?,?,?)",
                        _p(new_branch_id, new_history_id, "main", new_root_state_id))
            con.execute("INSERT INTO analysis_states VALUES (?,?,?,?,?,?)",
                        _p(new_root_state_id, new_history_id, new_branch_id, "", "", _now()))

            prev_new_state_id = new_root_state_id
            artifact_copies: dict[str, str] = {}
            version_copies: dict[str, str] = {}
            state_copies: dict[str, str] = {}
            for step_id in step_ids:
                step_row = con.execute(
                    """SELECT output_state_id, agent_id, env_id, operation_id,
                              func_name, raw_line, param_fingerprint
                       FROM analysis_steps WHERE step_id = ?""",
                    _p(step_id),
                ).fetchone()
                if step_row is None:
                    raise ValueError(f"step_id {step_id!r} not found")
                (orig_output_state_id, orig_agent_id, orig_env_id, operation_id,
                 func_name, raw_line, param_fingerprint) = step_row

                agent_row = con.execute(
                    "SELECT agent_type, username, name, model, config FROM agents WHERE agent_id = ?",
                    _p(orig_agent_id),
                ).fetchone()
                env_row = con.execute(
                    "SELECT tool_version, library_versions, runtime FROM runtime_environments WHERE env_id = ?",
                    _p(orig_env_id),
                ).fetchone()

                new_agent_id = str(uuid.uuid4())
                con.execute("INSERT INTO agents VALUES (?,?,?,?,?,?,?)",
                            _p(new_agent_id, new_history_id, *agent_row))
                con.execute("INSERT OR IGNORE INTO history_agents VALUES (?,?)",
                            _p(new_history_id, new_agent_id))
                new_env_id = str(uuid.uuid4())
                con.execute("INSERT INTO runtime_environments VALUES (?,?,?,?,?)",
                            _p(new_env_id, new_history_id, env_row[0], env_row[1], env_row[2]))

                new_output_state_id = str(uuid.uuid4())
                new_step_id = str(uuid.uuid4())
                con.execute("INSERT INTO analysis_states VALUES (?,?,?,?,?,?)",
                            _p(new_output_state_id, new_history_id, new_branch_id,
                               new_step_id, prev_new_state_id, _now()))
                con.execute(
                    "INSERT INTO analysis_steps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    _p(new_step_id, new_history_id, prev_new_state_id, new_output_state_id,
                       new_agent_id, new_env_id, operation_id, func_name,
                       raw_line or "", param_fingerprint or "", _now()),
                )

                pvs = con.execute(
                    "SELECT param_id, value_type, value_json FROM parameter_values WHERE step_id = ?",
                    _p(step_id),
                ).fetchall()
                for param_id, value_type, value_json in pvs:
                    con.execute("INSERT INTO parameter_values VALUES (?,?,?,?,?)",
                                _p(str(uuid.uuid4()), new_step_id, param_id, value_type, value_json))

                delta_row = con.execute(
                    """SELECT kind, mutation_type, modification_type, rows_delta,
                              columns_added, columns_removed, dtype_changes
                       FROM deltas WHERE step_id = ?""",
                    _p(step_id),
                ).fetchone()
                if delta_row:
                    con.execute("INSERT INTO deltas VALUES (?,?,?,?,?,?,?,?,?)",
                                _p(str(uuid.uuid4()), new_step_id, *delta_row))

                # What the state holds, as versions that hold content: its mapping rows, or (a state recorded
                # before 0.13) its own rows with each stand-in resolved to the version it stands for.
                held = con.execute(
                    "SELECT artifact_id, artifact_state_id FROM state_artifacts WHERE state_id = ?",
                    _p(orig_output_state_id)).fetchall()
                if not held:
                    held = []
                    for artifact_id, version, mime_type, content_ref in con.execute(
                            "SELECT artifact_id, artifact_state_id, mime_type, content_ref FROM artifact_states "
                            "WHERE analysis_state_id = ? ORDER BY artifact_state_id", _p(orig_output_state_id)).fetchall():
                        real = self._real_version_on(con, version, artifact_id, mime_type, content_ref)
                        if real is not None:  # a broken stand-in holds no content: nothing to copy
                            held.append((artifact_id, real))
                state_copies[orig_output_state_id] = new_output_state_id
                for orig_artifact_id, orig_version in held:
                    # an artifact and a version are copied once, however many states list them
                    if orig_artifact_id not in artifact_copies:
                        artifact_copies[orig_artifact_id] = str(uuid.uuid4())
                        con.execute(
                            "INSERT INTO artifacts SELECT ?, ?, name, artifact_type FROM artifacts WHERE artifact_id = ?",
                            _p(artifact_copies[orig_artifact_id], new_history_id, orig_artifact_id))
                    if orig_version not in version_copies:
                        version_copies[orig_version] = str(uuid.uuid4())
                        # at the state that created it when that is in the chain, else at the clone's root (no step
                        # there; see the docstring)
                        owner = con.execute("SELECT analysis_state_id FROM artifact_states WHERE artifact_state_id = ?",
                                            _p(orig_version)).fetchone()
                        at = state_copies.get(owner[0] if owner else None, new_root_state_id)
                        con.execute(
                            "INSERT INTO artifact_states SELECT ?, ?, ?, mime_type, checksum, content_ref, size_bytes "
                            "FROM artifact_states WHERE artifact_state_id = ?",
                            _p(version_copies[orig_version], artifact_copies[orig_artifact_id], at, orig_version))
                    con.execute("INSERT INTO state_artifacts VALUES (?,?,?)",
                                _p(new_output_state_id, artifact_copies[orig_artifact_id], version_copies[orig_version]))

                prev_new_state_id = new_output_state_id

            con.execute("UPDATE analysis_histories SET active_state_id = ? WHERE history_id = ?",
                        _p(prev_new_state_id, new_history_id))
            _commit(con)
            return new_history_id
        except Exception as e:
            log_storage_error(e, component="materialize_curated_history")
            raise
        finally:
            con.close()

    # ------------------------------------------------------------------
    # Artifact persistence (synchronous)
    # ------------------------------------------------------------------

    def save_artifact(self, node_id: str, obj: Any, *, kind: str = "dataframe",
                      parent_state_id: str = "",
                      parent_artifact_state_id: str = "") -> Optional[str]:
        """Persist *obj* to disk. Returns the file path, or None on failure."""
        if kind == "figure":
            return self._save_plotly_figure(node_id, obj)
        if kind == "pickle":
            return self._save_pickle(node_id, obj)
        if kind == "filter_index":
            return self._save_filter_index(node_id, obj, parent_state_id,
                                           parent_artifact_state_id=parent_artifact_state_id)
        if kind in ("ui_state_alias", "artifact_alias"):
            # Same mechanism, two names: "ui_state_alias" for a UI-interaction
            # step's own artifact; "artifact_alias" is what older histories used.
            return self._save_ui_state_alias(node_id, parent_artifact_state_id=parent_artifact_state_id)
        return self._save_dataframe(node_id, obj)

    def _save_ui_state_alias(self, node_id: str, *, parent_artifact_state_id: str) -> Optional[str]:
        """Write ``<node_id>.ui_alias.json`` = {parent_artifact_state_id}. No data copy.

        Used when a UI-interaction step (tracker/ui_interactions.py) produces a new AnalysisState whose
        underlying DataFrame is unchanged from its parent (only the widget's
        view configuration changed) — load_artifact resolves this by
        delegating straight to the parent's own artifact, so a chatty widget
        never triggers a repeated Parquet write of the same data.
        """
        try:
            path = self.artifact_dir / f"{node_id}.ui_alias.json"
            with open(str(path), "w", encoding="utf-8") as f:
                json.dump({"parent_artifact_state_id": parent_artifact_state_id}, f)
            return str(path)
        except Exception as e:
            log_storage_error(e, component="_save_ui_state_alias", node_id=node_id)
            return None

    def _save_dataframe(self, node_id: str, df: Any) -> Optional[str]:
        """Write *df* to ``<artifact_dir>/<node_id>.parquet``."""
        path = self.artifact_dir / f"{node_id}.parquet"
        try:
            module = type(df).__module__ or ""
            if "polars" in module:
                df.write_parquet(str(path))
            elif _parquet_would_change_dtypes(df):
                path.unlink(missing_ok=True)
                return self._save_pickle(node_id, df)
            else:
                df.to_parquet(str(path))
            return str(path)
        except Exception as e:
            # Parquet needs one type per column (an int next to a str in an
            # object column is rejected); keep the exact frame as a pickle
            # instead of recording a step that has no artifact.
            log_storage_error(e, component="save_artifact", node_id=node_id,
                              note="Parquet write failed; falling back to pickle")
            path.unlink(missing_ok=True)
            return self._save_pickle(node_id, df)

    def _save_pickle(self, node_id: str, obj: Any) -> Optional[str]:
        """Write *obj* to ``<artifact_dir>/<node_id>.pkl`` (Series, scalars, models, ...)."""
        path = self.artifact_dir / f"{node_id}.pkl"
        try:
            with open(str(path), "wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            return str(path)
        except Exception as e:
            log_storage_error(e, component="_save_pickle", node_id=node_id,
                              note=f"{type(obj).__name__} cannot be pickled; no artifact stored")
            path.unlink(missing_ok=True)
            return None

    def _save_plotly_figure(self, node_id: str, fig: Any) -> Optional[str]:
        """Write a Plotly figure as ``<artifact_dir>/<node_id>.plotly.json``."""
        try:
            import plotly.io as pio
            path = self.artifact_dir / f"{node_id}.plotly.json"
            with open(str(path), "w", encoding="utf-8") as f:
                f.write(pio.to_json(fig))
            return str(path)
        except Exception as e:
            log_storage_error(e, method="_save_plotly_figure", node_id=node_id)
            return None

    def _save_filter_index(self, node_id: str, df: Any, parent_state_id: str,
                           *, parent_artifact_state_id: str = "") -> Optional[str]:
        """Write ``<node_id>.filter.json`` = {parent_state_id, index}. No Parquet written."""
        try:
            index_values = df.index.tolist()
            safe = [v if isinstance(v, (int, float, str, bool)) else str(v) for v in index_values]
            path = self.artifact_dir / f"{node_id}.filter.json"
            payload: dict = {"parent_state_id": parent_state_id, "index": safe}
            if parent_artifact_state_id:
                payload["parent_artifact_state_id"] = parent_artifact_state_id
            with open(str(path), "w", encoding="utf-8") as f:
                json.dump(payload, f)
            return str(path)
        except Exception as e:
            log_storage_error(e, component="_save_filter_index", node_id=node_id)
            return None

    def load_artifact(self, artifact_state_id: str) -> Any:
        """
        Load the object stored for an artifact_state_id.

        Dispatch is based on the recorded mime_type:
          - application/vnd.apache.parquet → pandas DataFrame (currently the only
            implemented serialisation format)
          - anything else → NotImplementedError (future: process models, rulesets, …)

        Returns None when the artifact_state_id is not found in the DB.
        """
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT mime_type, content_ref, artifact_id FROM artifact_states WHERE artifact_state_id = ?",
                _p(artifact_state_id),
            ).fetchone()
            target = (self._alias_target(con, artifact_state_id, row[2], row[1])
                      if row and row[1] and row[0] == self._ALIAS_MIME else None)
        finally:
            con.close()

        if not row or not row[1]:
            return None

        mime_type, content_ref, artifact_id = row

        if mime_type == "application/vnd.apache.parquet":
            try:
                import pandas as pd
                return pd.read_parquet(content_ref)
            except Exception as e:
                log_storage_error(e, component="load_artifact", artifact_state_id=artifact_state_id)
                return None

        if mime_type == "application/x-pmprov-pickle":
            try:
                with open(content_ref, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                log_storage_error(e, component="load_artifact", artifact_state_id=artifact_state_id)
                return None

        if mime_type == "application/vnd.plotly.v1+json":
            try:
                import plotly.io as pio
                with open(content_ref, "r", encoding="utf-8") as f:
                    return pio.from_json(f.read())
            except Exception as e:
                log_storage_error(e, component="load_artifact", artifact_state_id=artifact_state_id)
                return None

        if mime_type == "application/x-pmprov-filter-index+json":
            try:
                with open(content_ref, "r", encoding="utf-8") as f:
                    filter_data = json.load(f)
                index_values = filter_data["index"]
                # Prefer the direct artifact_state_id stored at write time (no join needed).
                parent_artifact_state_id = filter_data.get("parent_artifact_state_id")
                if parent_artifact_state_id is None:
                    # Fallback for filter.json files written without the direct reference.
                    parent_state_id = filter_data["parent_state_id"]
                    parent_artifact_state_id = self.load_output_artifact_state_id(parent_state_id)
                if parent_artifact_state_id is None:
                    return None
                parent_df = self.load_artifact(parent_artifact_state_id)
                if parent_df is None:
                    return None
                return parent_df.loc[index_values]
            except Exception as e:
                log_storage_error(e, component="load_artifact", artifact_state_id=artifact_state_id)
                return None

        if mime_type == self._ALIAS_MIME:  # a stand-in: the content of the version it stands for (see _alias_target)
            try:
                if not target or target == artifact_state_id:
                    return None
                return self.load_artifact(target)
            except Exception as e:
                log_storage_error(e, component="load_artifact", artifact_state_id=artifact_state_id)
                return None

        # Future artifact types (process models, rulesets, etc.) would be handled here.
        raise NotImplementedError(
            f"load_artifact: no deserialiser implemented for mime_type='{mime_type}' "
            f"(artifact_state_id={artifact_state_id}). "
            "Add a handler here when support for this type is introduced."
        )

    @staticmethod
    def _single_alias_target_on(con, artifact_state_id: str, artifact_id: str, written: str) -> Optional[str]:
        """The artifact state an alias file with one target stands for (None when there is none).

        Before 0.12 a step wrote the links of all the artifacts it left untouched to one file name, each over the
        one before, so the file kept the target of the last link only and every other link of that step (and a
        UI-interaction step's own alias) read back as that artifact. An alias always stands for a state of its
        own artifact, so a written target of another artifact (or one that is not stored) is such an overwritten
        one. The link is then read from the rows: the last state of this artifact that holds content, recorded no
        later than the alias's own state. Nothing stored is changed. Without such a state there is no target: the
        written one belongs to another artifact or is gone.
        """
        row = con.execute(
            "SELECT artifact_id FROM artifact_states WHERE artifact_state_id = ?", _p(written),
        ).fetchone()
        if row is not None and row[0] == artifact_id:
            return written
        found = con.execute(
            """
            SELECT x.artifact_state_id
            FROM artifact_states me
            JOIN analysis_states ms ON ms.state_id = me.analysis_state_id
            JOIN artifact_states x ON x.artifact_id = me.artifact_id
            JOIN analysis_states xs ON xs.state_id = x.analysis_state_id
            WHERE me.artifact_state_id = ?
              AND x.mime_type != 'application/x-pmprov-ui-alias+json'
              AND xs.timestamp <= ms.timestamp
            ORDER BY xs.timestamp DESC
            LIMIT 1
            """,
            _p(artifact_state_id),
        ).fetchone()
        return found[0] if found else None

    def load_artifact_by_path(self, path: str) -> Any:
        """Load an artifact directly from its file path (Parquet, Plotly JSON, or filter JSON)."""
        try:
            if path.endswith(".plotly.json"):
                import plotly.io as pio
                with open(path, "r", encoding="utf-8") as f:
                    return pio.from_json(f.read())
            if path.endswith(".filter.json"):
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            if path.endswith(".pkl"):
                with open(path, "rb") as f:
                    return pickle.load(f)
            import pandas as pd
            return pd.read_parquet(path)
        except Exception as e:
            log_storage_error(e, method="load_artifact_by_path", path=path)
            return None

    def load_artifact_index(self, state_id: str) -> Optional[list]:
        """Return the stored row-index values for a filter-index artifact, or None if absent."""
        path = self.artifact_dir / f"{state_id}.filter.json"
        if not path.is_file():
            return None
        try:
            with open(str(path), "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("index")
        except Exception:
            return None

    _ALIAS_MIME = "application/x-pmprov-ui-alias+json"

    @staticmethod
    def _scope(state_id: Optional[str], history_id: Optional[str], column: str) -> tuple[str, list]:
        """WHERE fragment and parameters selecting one state or every state of a history."""
        if state_id is not None:
            return f"{column} = ?", [state_id]
        return f"{column} IN (SELECT state_id FROM analysis_states WHERE history_id = ?)", [history_id]

    def _state_artifact_rows(self, con, *, state_id: Optional[str] = None,
                             history_id: Optional[str] = None) -> list[tuple[str, str, str]]:
        """(state_id, artifact_id, artifact_state_id) of what a state holds: the single place that decides
        between the two sources. A state with mapping rows is read from them, any other from its own
        artifact rows (only those are fetched). Give one state_id or a history_id (every state of it); one
        query per source."""
        mapped_where, params = self._scope(state_id, history_id, "state_id")
        mapped = con.execute(
            f"SELECT state_id, artifact_id, artifact_state_id FROM state_artifacts WHERE {mapped_where}",
            _p(*params)).fetchall()
        where, params = self._scope(state_id, history_id, "analysis_state_id")
        own = con.execute(
            f"SELECT analysis_state_id, artifact_id, artifact_state_id FROM artifact_states WHERE {where} "
            "AND NOT EXISTS (SELECT 1 FROM state_artifacts m WHERE m.state_id = artifact_states.analysis_state_id)",
            _p(*params)).fetchall()
        return mapped + own

    def _own_versions(self, con, *, state_id: Optional[str] = None,
                      history_id: Optional[str] = None) -> dict[str, tuple]:
        """state_id -> (artifact_state_id, artifact_id, mime_type, size_bytes) of the version the state's own
        step created (never a stand-in): the single place that defines it. With several, the lowest id."""
        where, params = self._scope(state_id, history_id, "analysis_state_id")
        rows = con.execute(
            f"SELECT analysis_state_id, artifact_state_id, artifact_id, mime_type, size_bytes "
            f"FROM artifact_states WHERE {where} AND mime_type != '{self._ALIAS_MIME}' "
            f"ORDER BY artifact_state_id", _p(*params)).fetchall()
        result: dict[str, tuple] = {}
        for row in rows:
            result.setdefault(row[0], row[1:])
        return result

    def load_output_artifact_state_id(self, output_state_id: str) -> Optional[str]:
        """Return the artifact_state_id this state's own step actually
        produced (materialized new content here), or None.

        Deliberately excludes stand-in rows (mime_type
        'application/x-pmprov-ui-alias+json') -- a UI-interaction step's alias,
        or (in histories recorded before 0.13) a link to an artifact this
        state's step did NOT touch, carried forward for the "what's the
        current artifact set" overview. Answering "does THIS state have its
        own materialized artifact" must ignore them, or every state would look
        snapshotted.
        """
        con = self._connect(read_only=True)
        try:
            row = self._own_versions(con, state_id=output_state_id).get(output_state_id)
            return row[0] if row else None
        finally:
            con.close()

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def load_graph(self, history_id: Optional[str] = None) -> dict:
        """Return states and steps as plain Python dicts."""
        where = "WHERE history_id = ?" if history_id else ""
        params = [history_id] if history_id else []
        con = self._connect(read_only=True)
        try:
            states = con.execute(
                f"SELECT state_id, history_id, branch_id, produced_by_step_id, derived_from_state_id, timestamp FROM analysis_states {where}",
                params).fetchall()
            steps = con.execute(
                f"SELECT step_id, history_id, input_state_id, output_state_id, func_name, raw_line, timestamp FROM analysis_steps {where}",
                params).fetchall()
        finally:
            con.close()
        return {
            "states": [{"state_id": r[0], "history_id": r[1], "branch_id": r[2],
                        "produced_by_step_id": r[3], "derived_from_state_id": r[4], "timestamp": r[5]}
                       for r in states],
            "steps": [{"step_id": r[0], "history_id": r[1], "input_state_id": r[2],
                       "output_state_id": r[3], "func_name": r[4], "raw_line": r[5], "timestamp": r[6]}
                      for r in steps],
        }

    def load_states_rich(self, history_id: str, *, with_artifacts: bool = True) -> list[dict]:
        """
        Return all analysis states for a history with branch names and artifact state IDs.

        Each entry contains:
          state_id, timestamp, branch_name, produced_by_step_id,
          derived_from_state_id, artifact_state_ids (list[str])

        With ``with_artifacts=False`` no artifact table is read and every
        ``artifact_state_ids`` is empty: for a caller that needs the states only.
        """
        con = self._connect(read_only=True)
        try:
            rows = con.execute("""
                SELECT s.state_id, s.timestamp, b.name AS branch_name,
                       s.produced_by_step_id, s.derived_from_state_id
                FROM analysis_states s
                JOIN analysis_branches b ON b.branch_id = s.branch_id
                WHERE s.history_id = ?
                ORDER BY s.timestamp
            """, _p(history_id)).fetchall()

            art_rows = self._state_artifact_rows(con, history_id=history_id) if with_artifacts else []
        finally:
            con.close()

        art_map: dict[str, list[str]] = {}
        for state_id, _artifact_id, ast_id in art_rows:
            art_map.setdefault(state_id, []).append(ast_id)

        return [
            {
                "state_id": r[0],
                "timestamp": r[1],
                "branch_name": r[2],
                "produced_by_step_id": r[3] or None,
                "derived_from_state_id": r[4] or None,
                "artifact_state_ids": art_map.get(r[0], []),
            }
            for r in rows
        ]

    def load_agents(self, history_id: str) -> list[dict]:
        """Return the agents linked to a history (name, model and config included).

        Databases written before the link table are backfilled when opened."""
        con = self._connect(read_only=True)
        try:
            rows = con.execute(
                """SELECT agent_id, agent_type, username, name, model, config
                   FROM agents
                   WHERE agent_id IN (SELECT agent_id FROM history_agents WHERE history_id = ?)
                   ORDER BY agent_id""",
                _p(history_id),
            ).fetchall()
        finally:
            con.close()
        return [
            {"agent_id": r[0], "agent_type": r[1], "username": r[2], "name": r[3],
             "model": r[4], "config": json.loads(r[5] or "{}")}
            for r in rows
        ]

    def load_state_detail(self, state_id: str) -> dict:
        """
        Return full metadata for a state: step, operation type, agent, environment,
        parameter values, and delta. Returns {} when state_id is not found.
        """
        con = self._connect(read_only=True)
        try:
            row = con.execute("""
                SELECT s.step_id, s.func_name, s.raw_line, s.timestamp,
                       s.param_fingerprint,
                       o.name AS op_name, ot.name AS op_type_name,
                       COALESCE(sc.name, '') AS category_name,
                       ag.agent_id, ag.agent_type, ag.username, ag.name, ag.model, ag.config,
                       e.tool_version, e.library_versions, e.runtime,
                       b.name AS branch_name
                FROM analysis_states st
                JOIN analysis_steps s ON s.output_state_id = st.state_id
                JOIN operations o ON o.operation_id = s.operation_id
                JOIN operation_types ot ON ot.type_id = o.operation_type_id
                LEFT JOIN step_categories sc ON sc.category_id = o.step_category_id
                JOIN agents ag ON ag.agent_id = s.agent_id
                JOIN runtime_environments e ON e.env_id = s.env_id
                JOIN analysis_branches b ON b.branch_id = st.branch_id
                WHERE st.state_id = ?
            """, _p(state_id)).fetchone()

            if row is None:
                return {}

            (step_id, func_name, raw_line, timestamp, param_fingerprint,
             op_name, op_type_name, category_name,
             agent_id, agent_type, username, agent_name, agent_model, agent_config,
             tool_version, library_versions_json, runtime, branch_name) = row

            pvs = con.execute(
                "SELECT param_id, value_type, value_json FROM parameter_values WHERE step_id = ?",
                _p(step_id),
            ).fetchall()

            delta_row = con.execute(
                """SELECT kind, mutation_type, modification_type, rows_delta,
                          columns_added, columns_removed, dtype_changes
                   FROM deltas WHERE step_id = ?""",
                _p(step_id),
            ).fetchone()

        finally:
            con.close()

        params = [
            {"param_id": r[0], "value_type": r[1], "value": json.loads(r[2])}
            for r in pvs
        ]

        delta = None
        if delta_row:
            delta = {
                "kind": delta_row[0],
                "mutation_type": delta_row[1],
                "modification_type": delta_row[2],
                "rows_delta": delta_row[3],
                "columns_added": json.loads(delta_row[4] or "[]"),
                "columns_removed": json.loads(delta_row[5] or "[]"),
                "dtype_changes": json.loads(delta_row[6] or "{}"),
            }

        return {
            "state_id": state_id,
            "step_id": step_id,
            "timestamp": timestamp,
            "branch_name": branch_name,
            "func_name": func_name,
            "raw_line": raw_line,
            "param_fingerprint": param_fingerprint,
            "operation": {"name": op_name, "type": op_type_name, "category": category_name or None},
            "agent": {
                "agent_id": agent_id, "agent_type": agent_type, "username": username,
                "name": agent_name, "model": agent_model,
                "config": json.loads(agent_config or "{}"),
            },
            "environment": {
                "tool_version": tool_version,
                "library_versions": json.loads(library_versions_json or "{}"),
                "runtime": runtime,
            },
            "params": params,
            "delta": delta,
        }

    def load_ancestor_chain(self, state_id: str) -> list[dict]:
        """
        Walk the parent chain from state_id back toward the root, stopping at
        (and including) the nearest ancestor that already has a materialized
        artifact. Returns [] if state_id is unknown or is the root state.

        If NO ancestor on the chain has a materialized artifact (e.g. FC-3's
        snapshot_policy/snapshot_policy_for_type disabled snapshotting for every
        operation involved), this walks all the way back to — but not including —
        the root, and every returned entry has has_artifact=False. Callers that
        need an artifact-bearing starting point (e.g.
        RuntimeTracker.create_independent_history_from_state) must check
        chain[0]["has_artifact"] rather than assume it's always True.

        Returns
        -------
        Ordered list, oldest -> target, of
        {"state_id", "step_id", "func_name", "raw_line", "has_artifact"}.
        """
        con = self._connect(read_only=True)
        try:
            chain: list[dict] = []
            current_id = state_id
            seen: set[str] = set()

            while current_id and current_id not in seen:
                seen.add(current_id)

                row = con.execute(
                    """
                    SELECT st.produced_by_step_id, s.step_id, s.func_name, s.raw_line,
                           s.input_state_id
                    FROM analysis_states st
                    LEFT JOIN analysis_steps s ON s.output_state_id = st.state_id
                    WHERE st.state_id = ?
                    """,
                    _p(current_id),
                ).fetchone()

                if row is None:
                    return []  # unknown state_id

                produced_by_step_id, step_id, func_name, raw_line, input_state_id = row
                if not produced_by_step_id:
                    break  # reached the root — no step to record for it

                # Excludes alias rows -- see load_output_artifact_state_id's
                # docstring. A state only counts as "has_artifact" here if
                # its own step actually materialized new content.
                has_artifact = con.execute(
                    """
                    SELECT 1 FROM artifact_states
                    WHERE analysis_state_id = ? AND content_ref IS NOT NULL
                      AND mime_type != 'application/x-pmprov-ui-alias+json'
                    LIMIT 1
                    """,
                    _p(current_id),
                ).fetchone() is not None

                chain.append({
                    "state_id": current_id,
                    "step_id": step_id,
                    "func_name": func_name,
                    "raw_line": raw_line,
                    "has_artifact": has_artifact,
                })

                if has_artifact:
                    break  # nearest usable snapshot found — stop walking further back

                current_id = input_state_id

            chain.reverse()
            return chain
        finally:
            con.close()

    def load_step_detail(self, step_id: str) -> dict:
        """
        Return full metadata for a step_id.

        Returns the same shape as load_state_detail() but keyed by step_id.
        Returns {} when step_id is not found.
        """
        con = self._connect(read_only=True)
        try:
            row = con.execute("""
                SELECT s.step_id, s.output_state_id, s.func_name, s.raw_line, s.timestamp,
                       s.param_fingerprint,
                       o.name AS op_name, ot.name AS op_type_name,
                       COALESCE(sc.name, '') AS category_name,
                       ag.agent_id, ag.agent_type, ag.username, ag.name, ag.model, ag.config,
                       e.tool_version, e.library_versions, e.runtime,
                       b.name AS branch_name
                FROM analysis_steps s
                JOIN analysis_states st ON st.state_id = s.output_state_id
                JOIN operations o ON o.operation_id = s.operation_id
                JOIN operation_types ot ON ot.type_id = o.operation_type_id
                LEFT JOIN step_categories sc ON sc.category_id = o.step_category_id
                JOIN agents ag ON ag.agent_id = s.agent_id
                JOIN runtime_environments e ON e.env_id = s.env_id
                JOIN analysis_branches b ON b.branch_id = st.branch_id
                WHERE s.step_id = ?
            """, _p(step_id)).fetchone()

            if row is None:
                return {}

            (step_id_r, output_state_id, func_name, raw_line, timestamp, param_fingerprint,
             op_name, op_type_name, category_name,
             agent_id, agent_type, username, agent_name, agent_model, agent_config,
             tool_version, library_versions_json, runtime, branch_name) = row

            pvs = con.execute(
                "SELECT param_id, value_type, value_json FROM parameter_values WHERE step_id = ?",
                _p(step_id),
            ).fetchall()

            delta_row = con.execute(
                """SELECT kind, mutation_type, modification_type, rows_delta,
                          columns_added, columns_removed, dtype_changes
                   FROM deltas WHERE step_id = ?""",
                _p(step_id),
            ).fetchone()

        finally:
            con.close()

        params = [
            {"param_id": r[0], "value_type": r[1], "value": json.loads(r[2])}
            for r in pvs
        ]

        delta = None
        if delta_row:
            delta = {
                "kind": delta_row[0],
                "mutation_type": delta_row[1],
                "modification_type": delta_row[2],
                "rows_delta": delta_row[3],
                "columns_added": json.loads(delta_row[4] or "[]"),
                "columns_removed": json.loads(delta_row[5] or "[]"),
                "dtype_changes": json.loads(delta_row[6] or "{}"),
            }

        return {
            "step_id": step_id,
            "output_state_id": output_state_id,
            "timestamp": timestamp,
            "branch_name": branch_name,
            "func_name": func_name,
            "raw_line": raw_line,
            "param_fingerprint": param_fingerprint,
            "operation": {"name": op_name, "type": op_type_name, "category": category_name or None},
            "agent": {
                "agent_id": agent_id, "agent_type": agent_type, "username": username,
                "name": agent_name, "model": agent_model,
                "config": json.loads(agent_config or "{}"),
            },
            "environment": {
                "tool_version": tool_version,
                "library_versions": json.loads(library_versions_json or "{}"),
                "runtime": runtime,
            },
            "params": params,
            "delta": delta,
        }

    def load_branches(self, history_id: str) -> list[dict]:
        """
        Return all branches for a history with step counts and divergence points.
        divergence_point_id is None for the root branch (starts_at has no producing step).
        """
        con = self._connect(read_only=True)
        try:
            rows = con.execute("""
                SELECT b.branch_id, b.name, b.starts_at_state_id,
                       COUNT(DISTINCT s.step_id) AS step_count,
                       st.produced_by_step_id
                FROM analysis_branches b
                LEFT JOIN analysis_states ast ON ast.branch_id = b.branch_id
                LEFT JOIN analysis_steps s ON s.output_state_id = ast.state_id
                LEFT JOIN analysis_states st ON st.state_id = b.starts_at_state_id
                WHERE b.history_id = ?
                GROUP BY b.branch_id, b.name, b.starts_at_state_id, st.produced_by_step_id
            """, _p(history_id)).fetchall()
        finally:
            con.close()

        results = []
        for branch_id, name, starts_at, step_count, produced_by in rows:
            divergence = starts_at if (produced_by and produced_by.strip()) else None
            results.append({
                "branch_id": branch_id,
                "name": name,
                "starts_at_state_id": starts_at,
                "step_count": step_count,
                "divergence_point_id": divergence,
            })
        return results

    def find_latest_history_by_name(self, name: str) -> Optional[str]:
        """Most-recently-touched history_id with this exact name, or None.

        "Touched" = MAX(analysis_states.timestamp) for that history, not the
        history's own created_at -- so if two histories share a name (e.g.
        because `fresh=True` was used at some point), this always returns
        whichever one has actually been worked on more recently.
        """
        con = self._connect(read_only=True)
        try:
            row = con.execute("""
                SELECT h.history_id
                FROM analysis_histories h
                JOIN analysis_states s ON s.history_id = h.history_id
                WHERE h.name = ?
                GROUP BY h.history_id
                ORDER BY MAX(s.timestamp) DESC
                LIMIT 1
            """, _p(name)).fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def load_history(self, history_id: str) -> Optional[dict]:
        """Return {history_id, name, active_state_id} for history_id, or None if unknown."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT history_id, name, active_state_id FROM analysis_histories WHERE history_id = ?",
                _p(history_id),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {
            "history_id": row[0],
            "name": row[1] or None,
            "active_state_id": row[2] or None,
        }

    def find_root_state_id(self, history_id: str) -> Optional[str]:
        """The one state in history_id with no produced_by_step_id, or None."""
        con = self._connect(read_only=True)
        try:
            row = con.execute("""
                SELECT state_id FROM analysis_states
                WHERE history_id = ?
                  AND (produced_by_step_id IS NULL OR produced_by_step_id = '')
                LIMIT 1
            """, _p(history_id)).fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def load_state_branch_id(self, state_id: str) -> Optional[str]:
        """The branch_id state_id belongs to, or None if state_id is unknown."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT branch_id FROM analysis_states WHERE state_id = ?",
                _p(state_id),
            ).fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def load_branch(self, branch_id: str) -> Optional[dict]:
        """Return {branch_id, history_id, name, starts_at_state_id} for branch_id, or None."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT branch_id, history_id, name, starts_at_state_id FROM analysis_branches WHERE branch_id = ?",
                _p(branch_id),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {"branch_id": row[0], "history_id": row[1], "name": row[2], "starts_at_state_id": row[3]}

    def load_child_steps(self, state_id: str) -> list[dict]:
        """Return every AnalysisStep whose input_state_id is state_id — i.e. every
        step that has already been executed starting from this exact state,
        possibly on different branches. Used by the manual-branching model
        (RuntimeTracker._resolve_input_state) to decide, after a checkout,
        whether the next step re-treads an existing path or diverges from it.
        """
        con = self._connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT s.step_id, s.func_name, s.output_state_id, st.branch_id, s.param_fingerprint
                FROM analysis_steps s
                JOIN analysis_states st ON st.state_id = s.output_state_id
                WHERE s.input_state_id = ?
                """,
                _p(state_id),
            ).fetchall()
        finally:
            con.close()
        return [
            {"step_id": r[0], "func_name": r[1], "output_state_id": r[2],
             "branch_id": r[3], "param_fingerprint": r[4]}
            for r in rows
        ]

    def load_cell_executions(self, history_id: str) -> dict:
        """Rebuild the {func_name: [execution, ...]} shape RuntimeTracker._cell_executions
        uses for auto-branch divergence detection, from every step ever recorded
        for history_id (across all its branches), oldest first.
        """
        con = self._connect(read_only=True)
        try:
            rows = con.execute("""
                SELECT s.func_name, s.input_state_id, s.output_state_id,
                       s.param_fingerprint, st.branch_id
                FROM analysis_steps s
                JOIN analysis_states st ON st.state_id = s.output_state_id
                WHERE s.history_id = ?
                ORDER BY s.timestamp
            """, _p(history_id)).fetchall()
        finally:
            con.close()

        executions: dict = {}
        for func_name, input_state_id, output_state_id, param_fingerprint, branch_id in rows:
            executions.setdefault(func_name, []).append({
                "input_state_id": input_state_id,
                "output_state_id": output_state_id,
                "param_fingerprint": param_fingerprint,
                "branch_id": branch_id,
            })
        return executions

    def find_operation_by_name(self, func_name: str) -> Optional[dict]:
        """The existing global Operation for func_name, or None if never recorded.

        Operations/OperationTypes have no history_id -- they're global reference
        data (docs/claude/domain-model.md) -- so this is intentionally not scoped
        to any one history.
        """
        con = self._connect(read_only=True)
        try:
            row = con.execute("""
                SELECT o.operation_id, o.operation_type_id, ot.name, o.step_category_id
                FROM operations o
                JOIN operation_types ot ON ot.type_id = o.operation_type_id
                WHERE o.name = ?
                LIMIT 1
            """, _p(func_name)).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {
            "operation_id": row[0],
            "operation_type_id": row[1],
            "operation_type_name": row[2],
            "step_category_id": row[3],
        }

    def load_last_step_params(
        self, history_id: str, state_id: str, func_name: str
    ) -> Optional[list[dict]]:
        """Params of the nearest AnalysisStep for func_name in state_id's lineage.

        Walks the ancestor chain of state_id (via produced_by_step_id /
        input_state_id) back toward the root, looking for the most recent step
        matching func_name. This is deliberately NOT scoped by branch_id:
        `_detect_and_apply_branch` forks a new branch starting at the
        diverging step, so every step before the divergence point keeps the
        parent branch's id. Filtering by branch_id would miss those steps
        even though they are part of this state's real lineage.

        Returns the same {"param_id", "value_type", "value"} row shape as
        load_state_detail's params list, or None if func_name was never
        called anywhere in state_id's ancestry.
        """
        def _decode_params(rows: list) -> list[dict]:
            result = []
            for r in rows:
                parsed = json.loads(r[2])
                # Unwrap Scalar/List/Dict parameter values to their inner "value" field for callers
                # (e.g. Task 2's `last_call_params`). ArtifactStateParameterValue and LambdaParameterValue
                # have no top-level "value" key and pass through unchanged. This differs from load_state_detail,
                # which returns the raw row shape; this method's purpose is to decode params for direct use.
                actual_value = parsed.get("value", parsed) if isinstance(parsed, dict) and "value" in parsed else parsed
                result.append({
                    "param_id": r[0],
                    "value_type": r[1],
                    "value": actual_value
                })
            return result

        con = self._connect(read_only=True)
        try:
            current_id = state_id
            seen: set[str] = set()
            while current_id and current_id not in seen:
                seen.add(current_id)
                row = con.execute(
                    "SELECT produced_by_step_id FROM analysis_states WHERE state_id = ?",
                    _p(current_id),
                ).fetchone()
                if row is None or not row[0]:
                    break  # reached root or unknown state
                step_id = row[0]
                step_row = con.execute(
                    "SELECT func_name, input_state_id FROM analysis_steps WHERE step_id = ?",
                    _p(step_id),
                ).fetchone()
                if step_row is None:
                    break
                step_func_name, input_state_id = step_row
                if step_func_name == func_name:
                    pvs = con.execute(
                        "SELECT param_id, value_type, value_json FROM parameter_values WHERE step_id = ?",
                        _p(step_id),
                    ).fetchall()
                    return _decode_params(pvs)
                current_id = input_state_id or None
        finally:
            con.close()
        return None

    def load_operations_by_category(self, history_id: str) -> list[dict]:
        """
        Return all steps for a history with their StepCategory names.
        Steps with no registered category appear with category=None.
        """
        con = self._connect(read_only=True)
        try:
            rows = con.execute("""
                SELECT s.func_name, ot.name AS op_type, sc.name AS category
                FROM analysis_steps s
                JOIN operations o ON o.operation_id = s.operation_id
                JOIN operation_types ot ON ot.type_id = o.operation_type_id
                LEFT JOIN step_categories sc ON sc.category_id = o.step_category_id
                WHERE s.history_id = ?
            """, _p(history_id)).fetchall()
        finally:
            con.close()
        return [{"func_name": r[0], "op_type": r[1], "category": r[2]} for r in rows]

    def load_artifact_lifecycle(self, state_id: str) -> list[dict]:
        """
        Return the ordered evolution chain of the artifact associated with state_id, on the state's line (see
        _line_of): versions another branch made of the same artifact are not listed.
        Returns [] when no artifact is recorded for state_id.
        """
        con = self._connect(read_only=True)
        try:
            own = self._own_versions(con, state_id=state_id).get(state_id)
            if own is None:
                return []
            artifact_id = own[1]

            select = """
                SELECT ast.analysis_state_id, st.timestamp, s.func_name, s.raw_line,
                       ast.content_ref, ast.size_bytes, ast.checksum,
                       d.modification_type, d.rows_delta,
                       d.columns_added, d.columns_removed
            """
            joins = """
                LEFT JOIN analysis_steps s ON s.output_state_id = ast.analysis_state_id
                LEFT JOIN deltas d ON d.step_id = s.step_id
            """
            mapped = con.execute(
                "SELECT 1 FROM state_artifacts WHERE artifact_id = ? LIMIT 1", _p(artifact_id)).fetchone()
            if mapped:
                # Each real version once, at the state that first lists it: the state that created it when its
                # row carries that state's id (always so for the versions an older, 0.12, state created), else
                # the earliest state whose mapping lists it (a tuple's later output, a change made through
                # another name: their rows carry a fresh id).
                rows = con.execute(f"""
                    SELECT st.state_id, st.timestamp, s.func_name, s.raw_line,
                           ast.content_ref, ast.size_bytes, ast.checksum,
                           d.modification_type, d.rows_delta,
                           d.columns_added, d.columns_removed
                    FROM (SELECT o.artifact_state_id, COALESCE(own.state_id, f.state_id) AS state_id
                          FROM artifact_states o
                          LEFT JOIN analysis_states own ON own.state_id = o.analysis_state_id
                          LEFT JOIN (SELECT m.artifact_state_id, m.state_id,
                                            ROW_NUMBER() OVER (PARTITION BY m.artifact_state_id
                                                               ORDER BY ms.timestamp) AS rn
                                     FROM state_artifacts m JOIN analysis_states ms ON ms.state_id = m.state_id
                                     WHERE m.artifact_id = ?) f
                                 ON f.artifact_state_id = o.artifact_state_id AND f.rn = 1
                          WHERE o.artifact_id = ? AND o.mime_type != '{self._ALIAS_MIME}') v
                    JOIN artifact_states ast ON ast.artifact_state_id = v.artifact_state_id
                    JOIN analysis_states st ON st.state_id = v.state_id
                    LEFT JOIN analysis_steps s ON s.output_state_id = st.state_id
                    LEFT JOIN deltas d ON d.step_id = s.step_id
                    ORDER BY st.timestamp
                """, _p(artifact_id, artifact_id)).fetchall()
            else:
                rows = con.execute(select + """
                    FROM artifact_states ast
                    JOIN analysis_states st ON st.state_id = ast.analysis_state_id
                """ + joins + """
                    WHERE ast.artifact_id = ?
                    ORDER BY st.timestamp
                """, _p(artifact_id)).fetchall()
            line = self._line_of(con, state_id)
        finally:
            con.close()
        rows = [r for r in rows if r[0] in line]

        return [
            {
                "state_id": r[0],
                "timestamp": r[1],
                "func_name": r[2],
                "raw_line": r[3],
                "content_ref": r[4],
                "size_bytes": r[5],
                "checksum": r[6],
                "modification_type": r[7],
                "rows_delta": r[8],
                "columns_added": json.loads(r[9] or "[]"),
                "columns_removed": json.loads(r[10] or "[]"),
            }
            for r in rows
        ]

    @staticmethod
    def _line_of(con, state_id: str) -> set[str]:
        """The states of *state_id*'s line: its ancestors, itself and what follows it on its own branch.

        Two branches can version one artifact (both rebind a name); each lists its own versions only. Reads the
        ancestors and the states of the branch, not the whole history."""
        line = {row[0] for row in con.execute("""
            WITH RECURSIVE up(state_id, parent) AS (
                SELECT state_id, derived_from_state_id FROM analysis_states WHERE state_id = ?
                UNION
                SELECT s.state_id, s.derived_from_state_id FROM analysis_states s JOIN up ON s.state_id = up.parent
            )
            SELECT state_id FROM up
        """, _p(state_id)).fetchall()}  # ancestors, across branches (UNION: a loop in the data ends)
        line.add(state_id)
        rows = con.execute(
            "SELECT s.state_id, s.derived_from_state_id FROM analysis_states s "
            "JOIN analysis_states me ON me.state_id = ? AND s.history_id = me.history_id AND s.branch_id = me.branch_id",
            _p(state_id)).fetchall()
        children: dict[str, list[str]] = {}
        for child, parent in rows:
            if parent:
                children.setdefault(parent, []).append(child)
        todo = [state_id]
        while todo:  # descendants on the same branch
            for child in children.get(todo.pop(), []):
                if child not in line:
                    line.add(child)
                    todo.append(child)
        return line

    def load_artifact_path(self, artifact_state_id: str) -> Optional[str]:
        """Return the Parquet content_ref for an artifact_state_id, or None."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT content_ref FROM artifact_states WHERE artifact_state_id = ?",
                _p(artifact_state_id),
            ).fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def load_state_artifacts(self, state_id: str) -> list[dict]:
        """
        Every artifact linked to state_id (materialized or alias row), each with
        the raw_line/timestamp of the step that first produced it.

        Returns [{artifact_id, artifact_state_id, name, artifact_type,
        origin_raw_line, origin_timestamp}], oldest origin first. The origin
        fields are None when the artifact has no producing step on record.
        """
        con = self._connect(read_only=True)
        try:
            held = self._state_artifact_rows(con, state_id=state_id)
            info = {}
            if held:
                ids = sorted({r[1] for r in held})
                marks = ",".join("?" * len(ids))
                info = {r[0]: r[1:] for r in con.execute(
                    f"SELECT artifact_id, name, artifact_type FROM artifacts WHERE artifact_id IN ({marks})",
                    _p(*ids)).fetchall()}
            rows = [(artifact_id, artifact_state_id, *info[artifact_id])
                    for _sid, artifact_id, artifact_state_id in held if artifact_id in info]
            results = []
            for artifact_id, artifact_state_id, name, artifact_type in rows:
                origin = con.execute(
                    """
                    SELECT s.raw_line, s.timestamp
                    FROM artifact_states x
                    JOIN analysis_steps s ON s.output_state_id = x.analysis_state_id
                    WHERE x.artifact_id = ?
                      AND x.mime_type != 'application/x-pmprov-ui-alias+json'
                    ORDER BY s.timestamp
                    LIMIT 1
                    """,
                    _p(artifact_id),
                ).fetchone()
                results.append({
                    "artifact_id": artifact_id,
                    "artifact_state_id": artifact_state_id,
                    "name": name,
                    "artifact_type": artifact_type,
                    "origin_raw_line": origin[0] if origin else None,
                    "origin_timestamp": origin[1] if origin else None,
                })
        finally:
            con.close()
        results.sort(key=lambda r: r["origin_timestamp"] or "")
        return results

    def load_state_bindings(self, state_id: str) -> dict[str, str]:
        """Variable name -> artifact_state_id recorded when *state_id* was created ({} if none)."""
        con = self._connect(read_only=True)
        try:
            rows = con.execute(
                "SELECT name, artifact_state_id FROM state_bindings WHERE state_id = ?",
                _p(state_id),
            ).fetchall()
        finally:
            con.close()
        return {name: artifact_state_id for name, artifact_state_id in rows}

    def load_state_artifact_map(self, state_id: str) -> dict[str, str]:
        """Artifact id -> artifact_state_id that *state_id* holds ({} if it has no mapping rows)."""
        con = self._connect(read_only=True)
        try:
            rows = con.execute(
                "SELECT artifact_id, artifact_state_id FROM state_artifacts WHERE state_id = ?",
                _p(state_id),
            ).fetchall()
        finally:
            con.close()
        return {artifact_id: artifact_state_id for artifact_id, artifact_state_id in rows}

    def load_artifact_refs(self, artifact_state_ids: list[str]) -> dict[str, dict]:
        """For each stored id: its artifact, the artifact's type and the version that holds the content.

        {id: {"artifact_id", "artifact_type", "real_artifact_state_id"}}. The real version is the id itself
        when it holds content, and the version a stand-in stands for (resolved as load_artifact does, without
        loading data) when it is one. Ids that are not stored are left out, and so is a broken stand-in (it stands
        for no content; load_artifact gives None for it). One connection for the whole call.
        """
        refs: dict[str, dict] = {}
        con = self._connect(read_only=True)
        try:
            for artifact_state_id in artifact_state_ids:
                row = con.execute(
                    "SELECT s.artifact_id, a.artifact_type, s.mime_type, s.content_ref "
                    "FROM artifact_states s JOIN artifacts a ON a.artifact_id = s.artifact_id "
                    "WHERE s.artifact_state_id = ?", _p(artifact_state_id)).fetchone()
                if row is None:
                    continue
                artifact_id, artifact_type, mime_type, content_ref = row
                real = self._real_version_on(con, artifact_state_id, artifact_id, mime_type, content_ref)
                if real is None:
                    continue
                refs[artifact_state_id] = {"artifact_id": artifact_id, "artifact_type": artifact_type,
                                           "real_artifact_state_id": real}
        finally:
            con.close()
        return refs

    def load_version_mimes(self, artifact_state_ids: list[str]) -> dict[str, str]:
        """{artifact_state_id: mime type} for the stored ids, on one connection."""
        mimes: dict[str, str] = {}
        con = self._connect(read_only=True)
        try:
            for artifact_state_id in artifact_state_ids:
                row = con.execute("SELECT mime_type FROM artifact_states WHERE artifact_state_id = ?",
                                  _p(artifact_state_id)).fetchone()
                if row is not None:
                    mimes[artifact_state_id] = row[0]
        finally:
            con.close()
        return mimes

    def _real_version_on(self, con, artifact_state_id: str, artifact_id: str, mime_type: str,
                         content_ref: str) -> Optional[str]:
        """The version that holds the content a stored version stands for: itself, or what its stand-ins lead to.
        None for a broken stand-in (its target is gone, or the chain loops): it stands for no content."""
        real, seen = artifact_state_id, {artifact_state_id}
        while mime_type == self._ALIAS_MIME:
            target = self._alias_target(con, real, artifact_id, content_ref)
            if not target or target in seen:
                return None
            nxt = con.execute(
                "SELECT mime_type, content_ref FROM artifact_states WHERE artifact_state_id = ?",
                _p(target)).fetchone()
            if nxt is None:
                return None
            real, (mime_type, content_ref) = target, nxt
            seen.add(target)
        return real

    def _alias_target(self, con, artifact_state_id: str, artifact_id: str, content_ref: str) -> Optional[str]:
        """The artifact state a stand-in's file points at (None when it cannot be read): the single place that
        reads a stand-in's file, for load_artifact and the readers that resolve stand-ins without loading data.
        A ``links`` file holds the targets of all the artifacts a step left untouched (0.12); any other names
        one target (a UI-interaction step's alias, or a link file written before 0.12)."""
        try:
            with open(content_ref, "r", encoding="utf-8") as f:
                alias_data = json.load(f)
            if "links" in alias_data:
                return alias_data["links"].get(artifact_id)
            return self._single_alias_target_on(con, artifact_state_id, artifact_id,
                                                alias_data["parent_artifact_state_id"])
        except Exception as e:
            log_storage_error(e, component="_alias_target", artifact_state_id=artifact_state_id)
            return None

    def load_pipeline_by_name(self, name: str) -> Optional[str]:
        """Return the pipeline_id for the first pipeline with the given name, or None."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT pipeline_id FROM pipelines WHERE name = ? ORDER BY created_at DESC LIMIT 1",
                _p(name),
            ).fetchone()
            return row[0] if row else None
        finally:
            con.close()

    def load_pruned_view_config(self, view_id: str) -> Optional[dict]:
        """Return a saved pruned view's config, or None if view_id is unknown."""
        con = self._connect(read_only=True)
        try:
            row = con.execute(
                "SELECT history_id, name, created_at, config_json FROM pruned_views WHERE view_id = ?",
                _p(view_id),
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        history_id, name, created_at, config_json = row
        return {
            "view_id": view_id,
            "history_id": history_id,
            "name": name,
            "created_at": created_at,
            "config": json.loads(config_json),
        }

    def load_annotations(self, target_type: str, target_id: str) -> list[dict]:
        """
        Return every annotation attached to (target_type, target_id), each including
        the full set of co-targets it was created with (not just this one).
        """
        con = self._connect(read_only=True)
        try:
            annotation_ids = [
                r[0] for r in con.execute(
                    "SELECT annotation_id FROM annotation_targets WHERE target_type = ? AND target_id = ?",
                    _p(target_type, target_id),
                ).fetchall()
            ]
            results = []
            for annotation_id in annotation_ids:
                row = con.execute(
                    "SELECT text, agent_id, created_at FROM annotations WHERE annotation_id = ?",
                    _p(annotation_id),
                ).fetchone()
                if row is None:
                    continue
                text, agent_id, created_at = row
                targets = [
                    {"target_type": t[0], "target_id": t[1]}
                    for t in con.execute(
                        "SELECT target_type, target_id FROM annotation_targets WHERE annotation_id = ?",
                        _p(annotation_id),
                    ).fetchall()
                ]
                results.append({
                    "annotation_id": annotation_id,
                    "text": text,
                    "agent_id": agent_id,
                    "created_at": created_at,
                    "targets": targets,
                })
            return results
        finally:
            con.close()

    def load_tags(self, target_type: str, target_id: str) -> list[dict]:
        """Return every tag assigned to (target_type, target_id)."""
        con = self._connect(read_only=True)
        try:
            rows = con.execute(
                """
                SELECT ta.assignment_id, t.tag_id, t.name, ta.created_at
                FROM tag_assignments ta
                JOIN tags t ON t.tag_id = ta.tag_id
                WHERE ta.target_type = ? AND ta.target_id = ?
                """,
                _p(target_type, target_id),
            ).fetchall()
            return [
                {"assignment_id": r[0], "tag_id": r[1], "name": r[2], "created_at": r[3]}
                for r in rows
            ]
        finally:
            con.close()

    def load_pipeline_steps(self, pipeline_id: str) -> list[dict]:
        """Return step records for a pipeline in fragment order."""
        con = self._connect(read_only=True)
        try:
            fragments = con.execute(
                "SELECT step_ids, position FROM pipeline_fragments WHERE pipeline_id = ? ORDER BY position",
                _p(pipeline_id),
            ).fetchall()

            ordered_step_ids: list[str] = []
            for frag in fragments:
                ordered_step_ids.extend(json.loads(frag[0]))

            if not ordered_step_ids:
                return []

            placeholders = ",".join(["?"] * len(ordered_step_ids))
            rows = con.execute(
                f"SELECT step_id, func_name, raw_line FROM analysis_steps WHERE step_id IN ({placeholders})",
                ordered_step_ids,
            ).fetchall()
        finally:
            con.close()

        step_map = {r[0]: {"step_id": r[0], "func_name": r[1], "raw_line": r[2]} for r in rows}
        return [step_map[sid] for sid in ordered_step_ids if sid in step_map]

    def to_networkx(self, history_id: Optional[str] = None):
        """Build an in-memory ``networkx.DiGraph`` from the stored provenance DAG."""
        import networkx as nx  # optional dependency

        data = self.load_graph(history_id=history_id)
        G = nx.DiGraph()
        for s in data["states"]:
            G.add_node(s["state_id"], **{k: v for k, v in s.items() if k != "state_id"})
        for st in data["steps"]:
            G.add_edge(st["input_state_id"], st["output_state_id"],
                       func_name=st["func_name"], step_id=st["step_id"])
        return G

    # ------------------------------------------------------------------
    # Private write helpers (run inside the worker thread)
    # ------------------------------------------------------------------

    def _write_history(self, history) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO analysis_histories VALUES (?,?,?,?)",
                        _p(history.history_id, history.name or "", _now(), history.active_state_id or ""))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_history", history_id=history.history_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_branch(self, branch) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO analysis_branches VALUES (?,?,?,?)",
                        _p(branch.branch_id, branch.history_id, branch.name, branch.starts_at_state_id))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_branch", branch_id=branch.branch_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_state(self, state) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO analysis_states VALUES (?,?,?,?,?,?)",
                        _p(state.state_id, state.history_id, state.branch_id,
                           state.produced_by_step_id or "", state.derived_from_state_id or "", _now()))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_state", state_id=state.state_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_step(self, step, func_name, raw_line, param_fingerprint, history_id) -> None:
        con = self._connect()
        try:
            con.execute(
                "INSERT OR REPLACE INTO analysis_steps VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                _p(step.step_id, history_id, step.input_state_id, step.output_state_id,
                   step.agent_id, step.env_id, step.operation_id,
                   func_name, raw_line or "", param_fingerprint or "", _now()))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_step", func_name=func_name)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_operation(self, op, op_type, step_category=None) -> None:
        con = self._connect()
        try:
            if step_category is not None:
                con.execute("INSERT OR REPLACE INTO step_categories VALUES (?,?)",
                            _p(step_category.category_id, step_category.name))
            con.execute("INSERT OR REPLACE INTO operation_types VALUES (?,?)", _p(op_type.type_id, op_type.name))
            con.execute("INSERT OR REPLACE INTO operations (operation_id, name, operation_type_id, step_category_id) VALUES (?,?,?,?)",
                        _p(op.operation_id, op.name, op.operation_type_id, getattr(op, "step_category_id", None)))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_operation", operation=op.name)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_agent(self, agent, history_id) -> None:
        con = self._connect()
        try:
            details = (agent.agent_type.value, getattr(agent, "name", None), getattr(agent, "model", None),
                       json.loads(json.dumps(getattr(agent, "config", None) or {})))
            # An agent row is global (its id is the primary key) and immutable: earlier steps of
            # other histories read their model info from it. The link says which histories use it.
            existing = con.execute(
                "SELECT agent_type, name, model, config FROM agents WHERE agent_id = ?",
                _p(agent.agent_id),
            ).fetchone()
            if existing is None:
                con.execute("INSERT INTO agents (agent_id, history_id, agent_type, username, name, model, config) VALUES (?,?,?,?,?,?,?)",
                            _p(agent.agent_id, history_id, details[0], getattr(agent, "username", ""),
                               details[1], details[2], json.dumps(details[3])))
            elif (existing[0], existing[1], existing[2], json.loads(existing[3] or "{}")) != details:
                raise ValueError(
                    f"agent {agent.agent_id!r} already exists with different details; an agent's "
                    "details cannot change, register a new agent instead"
                )
            con.execute("INSERT OR IGNORE INTO history_agents VALUES (?,?)", _p(history_id, agent.agent_id))
            _commit(con)
        except ValueError:
            raise
        except Exception as e:
            log_storage_error(e, component="_write_agent", agent_id=agent.agent_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_env(self, env, history_id) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO runtime_environments VALUES (?,?,?,?,?)",
                        _p(env.env_id, history_id, env.tool_version,
                           json.dumps(env.library_versions), env.runtime or ""))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_env", env_id=env.env_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_param_values(self, pvs: list) -> None:
        con = self._connect()
        try:
            self._insert_rows(con, "parameter_values", 5, [
                (pv["parameter_value_id"], pv["step_id"], pv.get("parameter_id", ""), pv["value_type"],
                 json.dumps(pv, default=str))
                for pv in pvs
            ])
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_param_values")
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_artifact_records(self, artifact, artifact_state, history_id) -> None:
        con = self._connect()
        try:
            if artifact is not None:
                con.execute("INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?)",
                            _p(artifact.artifact_id, history_id, artifact.name, artifact.artifact_type.value))
            con.execute("INSERT OR REPLACE INTO artifact_states VALUES (?,?,?,?,?,?,?)",
                        _p(artifact_state.artifact_state_id, artifact_state.artifact_id,
                           artifact_state.analysis_state_id, artifact_state.mime_type,
                           artifact_state.checksum, artifact_state.content_ref, artifact_state.size_bytes))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_artifact_records",
                              artifact_state_id=artifact_state.artifact_state_id)
            raise
        finally:
            con.close()

    def _write_state_bindings(self, state_id: str, bindings: dict) -> None:
        con = self._connect()
        try:
            self._insert_rows(con, "state_bindings", 3,
                              [(state_id, name, artifact_state_id) for name, artifact_state_id in bindings.items()])
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_state_bindings", state_id=state_id)
            raise
        finally:
            con.close()

    def _write_delta(self, delta: dict, step_id: str) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO deltas VALUES (?,?,?,?,?,?,?,?,?)",
                        _p(str(uuid.uuid4()), step_id,
                           delta.get("kind", "unknown"), delta.get("mutation_type", ""),
                           delta.get("modification_type", ""), delta.get("rows_delta"),
                           json.dumps(delta.get("columns_added", [])),
                           json.dumps(delta.get("columns_removed", [])),
                           json.dumps(delta.get("dtype_changes", {}))))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_delta", step_id=step_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _update_history_active_state(self, history_id: str, active_state_id: str) -> None:
        con = self._connect()
        try:
            con.execute("UPDATE analysis_histories SET active_state_id=? WHERE history_id=?",
                        _p(active_state_id, history_id))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_update_history_active_state", history_id=history_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_pipeline(self, pipeline_id, history_id, name) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO pipelines VALUES (?,?,?,?)",
                        _p(pipeline_id, history_id, name, _now()))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_pipeline", pipeline_id=pipeline_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_fragment(self, fragment_id, pipeline_id, step_ids, position) -> None:
        con = self._connect()
        try:
            con.execute("INSERT OR REPLACE INTO pipeline_fragments VALUES (?,?,?,?)",
                        _p(fragment_id, pipeline_id, json.dumps(step_ids), position))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_fragment", fragment_id=fragment_id)
            raise  # store exception on the Future; callers that call .result() will see it
        finally:
            con.close()

    def _write_pruned_view(self, view_id, history_id, name, config) -> None:
        con = self._connect()
        try:
            con.execute("INSERT INTO pruned_views VALUES (?,?,?,?,?)",
                        _p(view_id, history_id, name, _now(), json.dumps(config)))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="save_pruned_view_sync", view_id=view_id)
            raise
        finally:
            con.close()

    def _write_annotation(self, annotation, targets) -> None:
        con = self._connect()
        try:
            con.execute(
                "INSERT INTO annotations VALUES (?,?,?,?)",
                _p(annotation.annotation_id, annotation.text, annotation.agent_id,
                   annotation.created_at.isoformat()),
            )
            for target in targets:
                con.execute(
                    "INSERT INTO annotation_targets VALUES (?,?,?)",
                    _p(annotation.annotation_id, target.target_type.value, target.target_id),
                )
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_annotation", annotation_id=annotation.annotation_id)
            raise
        finally:
            con.close()

    def _write_tag(self, name: str) -> str:
        """Return the existing tag_id for *name*, or create and return a new one."""
        con = self._connect()
        try:
            row = con.execute("SELECT tag_id FROM tags WHERE name = ?", _p(name)).fetchone()
            if row:
                return row[0]
            tag_id = str(uuid.uuid4())
            con.execute("INSERT INTO tags VALUES (?,?)", _p(tag_id, name))
            _commit(con)
            return tag_id
        except Exception as e:
            log_storage_error(e, component="_write_tag", name=name)
            raise
        finally:
            con.close()

    def _write_tag_assignment(self, assignment) -> None:
        con = self._connect()
        try:
            con.execute(
                "INSERT INTO tag_assignments VALUES (?,?,?,?,?)",
                _p(assignment.assignment_id, assignment.tag_id, assignment.target_type.value,
                   assignment.target_id, assignment.created_at.isoformat()),
            )
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_write_tag_assignment", assignment_id=assignment.assignment_id)
            raise
        finally:
            con.close()

    def _delete_annotation(self, annotation_id: str) -> None:
        con = self._connect()
        try:
            con.execute("DELETE FROM annotation_targets WHERE annotation_id = ?", _p(annotation_id))
            con.execute("DELETE FROM annotations WHERE annotation_id = ?", _p(annotation_id))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_delete_annotation", annotation_id=annotation_id)
            raise
        finally:
            con.close()

    def _update_annotation(self, annotation_id: str, text: str) -> bool:
        """Replace an annotation's text. Returns False if annotation_id is unknown."""
        con = self._connect()
        try:
            exists = con.execute(
                "SELECT 1 FROM annotations WHERE annotation_id = ?", _p(annotation_id)
            ).fetchone()
            if exists is None:
                return False
            con.execute(
                "UPDATE annotations SET text = ? WHERE annotation_id = ?", _p(text, annotation_id)
            )
            _commit(con)
            return True
        except Exception as e:
            log_storage_error(e, component="_update_annotation", annotation_id=annotation_id)
            raise
        finally:
            con.close()

    def _delete_tag_assignment(self, assignment_id: str) -> None:
        con = self._connect()
        try:
            con.execute("DELETE FROM tag_assignments WHERE assignment_id = ?", _p(assignment_id))
            _commit(con)
        except Exception as e:
            log_storage_error(e, component="_delete_tag_assignment", assignment_id=assignment_id)
            raise
        finally:
            con.close()
