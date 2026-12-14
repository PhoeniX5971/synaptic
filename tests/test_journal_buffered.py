"""Buffered stores keep storage off the run's thread and survive failing stores."""

import asyncio
import threading
import time

import pytest

import synaptic
from synaptic import Journal
from synaptic.journal import Buffered, MemoryStore, SQLiteStore
from tests.test_journal import tooled


class Slow(MemoryStore):
    def __init__(self, delay):
        super().__init__()
        self.delay, self.thread = delay, None

    def append(self, entry):
        self.thread = threading.current_thread().name
        time.sleep(self.delay)
        super().append(entry)


class AsyncStore:
    """A store written the way an async database driver would need."""

    def __init__(self):
        self.rows, self.closed = [], False

    async def append(self, entry):
        await asyncio.sleep(0)
        self.rows.append(entry)

    async def read(self, **filters):
        await asyncio.sleep(0)
        return [row for row in self.rows if all(row.get(k) == v for k, v in filters.items())]

    async def close(self):
        self.closed = True


def test_the_run_does_not_wait_for_a_slow_store_and_order_is_kept():
    slow = Slow(0.05)
    journal = Journal(Buffered(slow))
    started = time.monotonic()
    tooled(journal).run("go")
    elapsed = time.monotonic() - started
    assert elapsed < 0.25  # ten entries at 50 ms each would take half a second inline
    entries = journal.entries()  # waits for the queue
    assert [e["seq"] for e in entries] == list(range(1, 11)) and slow.thread == "synaptic-journal"
    assert journal.store.pending == 0
    journal.close()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_store_with_async_methods_works_from_sync_and_async_runs(mode):
    store = AsyncStore()
    journal = Journal(store, buffered=True)
    agent = tooled(journal)
    if mode == "sync":
        agent.run("go")
    else:
        asyncio.run(agent.arun("go"))
    assert len(journal.entries()) == 10
    assert [e["kind"] for e in journal.entries(kind="tool_call")] == ["tool_call"]
    journal.close()
    assert store.closed and len(store.rows) == 10


def test_a_failing_store_reports_once_keeps_entries_and_recovers():
    class Flaky(MemoryStore):
        calls = 0

        def append(self, entry):
            Flaky.calls += 1
            if Flaky.calls <= 3:
                raise OSError("database is locked")
            super().append(entry)

    flaky, seen = Flaky(), []
    store = Buffered(flaky, retry_after=0.02, on_error=lambda error, entry: seen.append((type(error).__name__, entry["seq"])))
    journal = Journal(store)
    assert tooled(journal).run("go").message == "done"  # the run is unaffected
    assert store.flush(timeout=5)
    assert seen == [("OSError", 1)] * 3 and store.failures == 3 and store.dropped == 0
    assert [e["seq"] for e in flaky.entries] == list(range(1, 11))  # nothing lost, order kept
    journal.close()


def test_a_dead_store_never_stalls_the_run_and_overflow_is_counted():
    class Dead:
        def append(self, entry):
            raise ConnectionError("unreachable")

        def read(self, **filters):
            return []

        def close(self):
            pass

    store = Buffered(Dead(), max_pending=3, retry_after=60)
    journal = Journal(store)
    with pytest.warns(RuntimeWarning, match="Journal store is failing: ConnectionError"):
        started = time.monotonic()
        assert tooled(journal).run("go").message == "done"
        deadline = time.monotonic() + 2
        while store.failures == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
    assert time.monotonic() - started < 2
    assert store.failures == 1 and store.dropped >= 6 and store.pending <= 4
    assert store.flush() is False and store.flush(timeout=0.05) is False
    store.close(timeout=0.2)
    with pytest.raises(RuntimeError, match="closed"):
        store.append({})


def test_block_mode_waits_instead_of_dropping():
    slow = Slow(0.01)
    store = Buffered(slow, max_pending=2, on_full="block")
    for index in range(12):
        store.append({"n": index})
    assert store.flush(timeout=5) and store.dropped == 0
    assert [entry["n"] for entry in slow.entries] == list(range(12))
    store.close()
    with pytest.raises(ValueError, match="on_full"):
        Buffered(MemoryStore(), on_full="ignore")


def test_buffered_sqlite_through_persist_and_strict_is_refused(tmp_path):
    journal = synaptic.persist(tmp_path / "runs.db", buffered=True)
    try:
        assert isinstance(journal.store, Buffered) and isinstance(journal.store.store, SQLiteStore)
        tooled().run("go")
        assert len(journal.entries()) == 10 and journal.usage()["tool_calls"] == 1
    finally:
        synaptic.persist(None)
        journal.close()
    with Journal(tmp_path / "runs.db") as reopened:
        assert len(reopened.entries()) == 10
    with pytest.raises(ValueError, match="strict"):
        Journal(MemoryStore(), strict=True, buffered=True)


def test_inline_store_failures_can_be_handled_and_backed_off():
    class Broken(MemoryStore):
        calls = 0

        def append(self, entry):
            Broken.calls += 1
            raise OSError("disk full")

    seen = []
    journal = Journal(Broken(), on_error=lambda error, entry: seen.append(entry["kind"]), retry_after=60)
    assert tooled(journal).run("go").message == "done"
    assert seen == ["run_start"] and Broken.calls == 1  # one attempt, then backed off
    assert journal.failures == 1 and journal.dropped == 9

    def bad_handler(error, entry):
        raise RuntimeError("handler bug")

    assert tooled(Journal(Broken(), on_error=bad_handler)).run("go").message == "done"


def test_new_entries_do_not_cut_the_retry_pause_short():
    attempts = []

    class Dead:
        def append(self, entry):
            attempts.append(entry)
            raise ConnectionError("unreachable")

        def read(self, **filters):
            return []

        def close(self):
            pass

    store = Buffered(Dead(), retry_after=60, on_error=lambda error, entry: None)
    store.append({"n": 0})
    deadline = time.monotonic() + 2
    while not attempts and time.monotonic() < deadline:
        time.sleep(0.005)
    for n in range(1, 20):  # Each append wakes the writer; it must go back to waiting.
        store.append({"n": n})
        time.sleep(0.005)
    assert len(attempts) == 1 and store.failures == 1
    store.close(timeout=0.2)
