"""Live progress from inside a running tool.

A tool, or anything it calls, reports with `progress(...)`. The agent that started the
call delivers each report at once as a `tool_progress` event, before the tool returns.
"""

import asyncio
import copy
from contextvars import ContextVar
from typing import Any, Callable, Optional

_active: ContextVar[Optional["ProgressSink"]] = ContextVar("synaptic_progress", default=None)
_END = object()


class ProgressSink:
    """Receives one tool call's progress reports and hands them to `deliver` in order."""

    def __init__(self, call: Any, deliver: Callable, loop=None) -> None:
        self.call, self._deliver, self._loop = call, deliver, loop
        self._queue: Optional[asyncio.Queue] = asyncio.Queue() if loop else None
        self._pump = loop.create_task(self._drain()) if loop else None

    def update(
        self, fraction: Optional[float] = None, message: Optional[str] = None,
        partial: Optional[str] = None,
    ) -> None:
        """Report progress: `fraction` done (0 to 1), a status line, a piece of output.

        May be called from the event loop or from a worker thread running a sync tool.
        """
        if fraction is not None:
            fraction = min(1.0, max(0.0, float(fraction)))
        report = {"call_id": self.call.id, "name": self.call.name, "fraction": fraction,
                  "message": message, "partial": partial}
        if self._loop is None or self._queue is None:
            self._deliver(copy.deepcopy(self.call), report)
        elif not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, report)

    async def _drain(self) -> None:
        assert self._queue is not None
        while (report := await self._queue.get()) is not _END:
            await self._deliver(copy.deepcopy(self.call), report)

    async def aclose(self) -> None:
        """Deliver everything reported so far; the tool's result is announced after this."""
        if self._loop is not None and self._queue is not None and self._pump is not None:
            self._loop.call_soon(self._queue.put_nowait, _END)  # After reports already scheduled.
            await self._pump


def current() -> Optional[ProgressSink]:
    """The sink of the tool call running in this context, if any."""
    return _active.get()


def progress(
    fraction: Optional[float] = None, message: Optional[str] = None, partial: Optional[str] = None
) -> bool:
    """Report progress for the tool call in progress. Returns False outside a tool call."""
    sink = _active.get()
    if sink is None:
        return False
    sink.update(fraction, message, partial)
    return True


class reporting:
    """Make `sink` the current one for the duration of a tool's execution."""

    def __init__(self, sink: ProgressSink) -> None:
        self.sink = sink

    def __enter__(self) -> ProgressSink:
        self._token = _active.set(self.sink)
        return self.sink

    def __exit__(self, *exc) -> None:
        _active.reset(self._token)
