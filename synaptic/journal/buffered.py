"""Write journal entries on a background thread so a run never waits for storage."""

import asyncio
import atexit
import inspect
import threading
import time
import warnings
from collections import deque
from concurrent.futures import Future
from typing import Any, Callable, Optional

from .stores import Entry


class Buffered:
    """Wrap any store, including one with `async def` methods, behind a queue.

    `append` returns at once; a worker thread writes in order. If the store fails,
    the entry is kept and retried after `retry_after` seconds, so nothing is lost
    while the queue has room. When more than `max_pending` entries are waiting, new
    ones are dropped and counted (`on_full="drop"`) or the caller waits (`"block"`).
    Failures call `on_error(error, entry)`, or warn once per outage if it is not given.

    A crash of the process can lose entries still in the queue; use a plain store
    with `strict=True` when every entry must be on disk before the run continues.
    """

    def __init__(
        self,
        store,
        *,
        max_pending: int = 10_000,
        on_full: str = "drop",
        retry_after: float = 5.0,
        on_error: Optional[Callable[[BaseException, Entry], Any]] = None,
    ) -> None:
        if on_full not in ("drop", "block") or max_pending < 1 or retry_after < 0:
            raise ValueError("on_full must be drop or block; limits must be positive")
        self.store, self.max_pending, self.on_full = store, max_pending, on_full
        self.retry_after, self.on_error = retry_after, on_error
        self.failures = self.dropped = 0
        self._queue: deque = deque()
        self._changed = threading.Condition()
        self._busy = self._closed = self._down = False
        self._thread = threading.Thread(target=self._work, name="synaptic-journal", daemon=True)
        self._thread.start()
        atexit.register(self._at_exit)

    @property
    def pending(self) -> int:
        with self._changed:
            return len(self._queue) + self._busy

    def append(self, entry: Entry) -> None:
        with self._changed:
            if self._closed:
                raise RuntimeError("Buffered store is closed")
            while len(self._queue) >= self.max_pending:
                if self.on_full == "drop":
                    self.dropped += 1
                    return
                self._changed.wait()
            self._queue.append(("append", entry, None))
            self._changed.notify_all()

    def read(self, **filters: Any) -> list[Entry]:
        """Everything written so far: waits for queued entries, then asks the store."""
        self.flush()
        return self._submit("read", filters).result()

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Wait until the queue is written; False if it was not empty within `timeout`."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while self._queue or self._busy:
                if self._down and timeout is None:
                    return False  # The store is failing; waiting forever would hang the caller.
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._changed.wait(0.05 if remaining is None else min(remaining, 0.05))
        return True

    def close(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self.flush(timeout)
        done = self._submit("close", None)
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        try:
            done.result(timeout)
        except Exception:
            pass

    def _at_exit(self) -> None:
        if not self._closed:
            self.close(timeout=5.0)

    def _submit(self, action: str, argument: Any) -> Future:
        future: Future = Future()
        with self._changed:
            self._queue.append((action, argument, future))
            self._changed.notify_all()
        return future

    def _call(self, loop, action: str, argument: Any) -> Any:
        method = getattr(self.store, action)
        result = method(**argument) if action == "read" else method() if action == "close" else method(argument)
        return loop.run_until_complete(result) if inspect.isawaitable(result) else result

    def _failed(self, error: BaseException, entry: Entry) -> None:
        self.failures += 1
        first, self._down = not self._down, True
        try:
            if self.on_error is not None:
                self.on_error(error, entry)
            elif first:
                warnings.warn("Journal store is failing: " + type(error).__name__, RuntimeWarning)
        except Exception:
            pass  # Reporting a failure must never stop the writer.

    def _work(self) -> None:
        loop = asyncio.new_event_loop()
        while True:
            with self._changed:
                while not self._queue:
                    if self._closed:
                        loop.close()
                        return
                    self._changed.wait(0.5)
                action, argument, future = self._queue[0]
                self._busy = True
            try:
                value = self._call(loop, action, argument)
            except BaseException as error:
                if future is not None:
                    future.set_exception(error)
                    self._finish()
                    continue
                self._failed(error, argument)
                with self._changed:
                    self._busy = False  # The entry stays at the head of the queue for a retry.
                    retry_at = time.monotonic() + self.retry_after
                    # New entries also notify this condition; they must not cut the pause short.
                    while not self._closed and (left := retry_at - time.monotonic()) > 0:
                        self._changed.wait(left)
                    if self._closed:
                        self._queue.clear()
                        self._changed.notify_all()
                continue
            self._down = False
            if future is not None:
                future.set_result(value)
            self._finish()

    def _finish(self) -> None:
        with self._changed:
            self._queue.popleft()
            self._busy = False
            self._changed.notify_all()
