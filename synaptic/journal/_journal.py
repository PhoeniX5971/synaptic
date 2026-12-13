"""The journal: an opt-in, append-only record of everything a model or agent run did."""

import threading
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional
from uuid import uuid4

from ..logging import _bus
from ._clean import clean
from .buffered import Buffered
from .stores import Entry, Store, open_store


class JournalError(RuntimeError):
    """A strict journal could not write an entry."""


class Journal:
    """Records entries to a store. Turn it on with `synaptic.persist(...)`.

    payloads: keep prompts, messages, arguments and results (True), or metadata only.
    chunks: also record every streamed text chunk.
    context: "summary" records how many entries each model call saw; "full" records them.
    snapshots: save the session at the end of every agent run, so it can be resumed.
    strict: a failed write raises JournalError instead of warning and continuing.
    on_error: called with (error, entry) for a failed write instead of a warning.
    retry_after: after a failed write, skip writing for this many seconds (entries are
        counted in `dropped`), so a store that fails slowly cannot stall every step.
    buffered: write on a background thread (see `Buffered`); the run never waits.
    prices: a `synaptic.Prices` table; adds `cost` to model responses and to `usage()`.
    secrets / redact: strings to blank out, and a function applied to every entry.
    """

    def __init__(
        self,
        store,
        *,
        payloads: bool = True,
        chunks: bool = False,
        context: str = "summary",
        snapshots: bool = True,
        strict: bool = False,
        secrets=(),
        redact: Optional[Callable[[Entry], Entry]] = None,
        on_error: Optional[Callable[[BaseException, Entry], Any]] = None,
        retry_after: Optional[float] = None,
        buffered: bool = False,
        prices: Any = None,
    ) -> None:
        if context not in ("summary", "full"):
            raise ValueError("context must be summary or full")
        opened = open_store(store)
        if buffered and not isinstance(opened, Buffered):
            opened = Buffered(opened, on_error=on_error)
        if strict and isinstance(opened, Buffered):
            raise ValueError("strict needs a store that writes immediately, not a buffered one")
        self.store: Store = opened
        self.on_error, self.retry_after, self.prices = on_error, retry_after, prices
        self.dropped, self._paused_until = 0, 0.0
        self.payloads, self.chunks, self.context = payloads, chunks, context
        self.snapshots, self.strict = snapshots, strict
        self.secrets, self.redact = tuple(secrets), redact
        self.failures = 0
        self._seq, self._lock = 0, threading.Lock()

    def record(self, kind: str, /, **data: Any) -> None:
        """Write one entry, stamped with time, order and the IDs of the run in progress."""
        with self._lock:
            self._seq += 1
            seq = self._seq
        entry: Entry = {
            "v": 1,
            "id": uuid4().hex,
            "seq": seq,
            "at": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            **_bus._correlation.get(),
            **data,
        }
        if self._paused_until and time.monotonic() < self._paused_until:
            self.dropped += 1  # The store failed moments ago; do not make this step wait on it.
            return
        try:
            entry = clean(entry, self.secrets, self.payloads)
            if self.redact is not None:
                entry = clean(self.redact(entry), self.secrets)
            self.store.append(entry)
            self._paused_until = 0.0
        except Exception as error:
            self.failures += 1
            if self.strict:
                raise JournalError(f"Journal write failed: {type(error).__name__}") from error
            if self.retry_after:
                self._paused_until = time.monotonic() + self.retry_after
            if self.on_error is not None:
                try:
                    self.on_error(error, entry)
                except Exception:
                    pass  # A failing handler must not break the run either.
            else:
                warnings.warn("Journal write failed: " + type(error).__name__, RuntimeWarning)

    def entries(self, **filters: Any) -> list[Entry]:
        """Entries in written order, filtered by any field (run_id, session_id, kind, ...)."""
        return self.store.read(**filters)

    def usage(self, **filters: Any) -> dict[str, Any]:
        """Totals (calls, tokens, time, errors, retries) over the matching entries."""
        from ._read import usage

        return usage(self.entries(**filters))

    def runs(self, **filters: Any) -> list[dict[str, Any]]:
        """One summary per run among the matching entries."""
        from ._read import runs

        return runs(self.entries(**filters))

    def session(self, session_id: str):
        """The most recently saved Session with this id, ready to resume; None if absent."""
        from ._read import latest_session

        return latest_session(self.entries(session_id=session_id, kind="session_snapshot"))

    @contextmanager
    def scope(self) -> Iterator["Journal"]:
        """Use this journal for everything run inside the block."""
        token = _scoped.set(self)
        try:
            yield self
        finally:
            _scoped.reset(token)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


_default: Optional[Journal] = None
_scoped: ContextVar[Optional[Journal]] = ContextVar("synaptic_journal", default=None)


def persist(store=None, **options: Any) -> Optional[Journal]:
    """Record everything in this process to `store`; `persist(None)` turns it off.

    `store` is a Store, a Journal, or a path (`.jsonl` for a line file, anything else
    for SQLite). Returns the active Journal.
    """
    global _default
    if store is None:
        _default = None
    else:
        _default = store if isinstance(store, Journal) else Journal(store, **options)
    return _default


def current(source: Any = None) -> Optional[Journal]:
    """The journal for `source`: its own, else the scoped one, else the process default."""
    return getattr(source, "journal", None) or _scoped.get() or _default


def record(kind: str, owner: Any = None, /, **data: Any) -> None:
    """Write an entry to the journal that applies to `owner`, if any is on."""
    journal = current(owner)
    if journal is not None:
        journal.record(kind, **data)


def _mirror(event: dict) -> None:
    """Copy MCP diagnostic events (connect, disconnect, tool, failures) into the journal."""
    journal = current()
    if journal is not None:
        data = {key: value for key, value in event.items() if key != "type"}
        journal.record(str(event["type"]).replace(".", "_"), **data)


_bus.mirror = _mirror
