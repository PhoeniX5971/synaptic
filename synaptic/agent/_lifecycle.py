"""Run lifecycle: explicit outcomes, model hand-back and queued-event delivery."""

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Optional

from ..core.base import UserMem
from ..core.base.content import media_content
from ..journal import _journal
from ..logging import _bus
from ..core._execution_state import Pause
from ._pause import paused_memory
from ._state import AgentState, media_refs
from .session import BudgetExceeded


def advance(loop, reply):
    """Step the loop generator: (next step, None) or (None, final response)."""
    try:
        return loop.send(reply), None
    except StopIteration as finished:
        return None, finished.value


class AgentLifecycle(AgentState):
    _extension_names: set = set()
    _model_journal = None
    budget: Any = None
    fallbacks: tuple = ()
    _fallbacks_left: list = []
    _started = 0.0
    spent: dict = {}

    def _switch(self, target) -> None:
        raise NotImplementedError

    def notify(self, event: str, *args: Any) -> None:
        raise NotImplementedError

    def _start(self) -> None:
        if self.session.state == "running":
            raise RuntimeError("Session is 'running'")
        self.session.state = "running"
        self._claim(self.model)
        self.model.history = self.session.history
        self.session.extensions.pop("final", None)  # A result belongs to the run that made it.
        self._started = time.monotonic()
        self.spent = {
            "model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "cached_tokens": 0, "cost": None, "seconds": 0.0,
        }
        primary = getattr(self, "_primary", None)
        if self.fallbacks and primary is not None and self.model is not primary:
            self._switch(primary)  # Each run tries the primary model first.
            self._claim(self.model)
        self._fallbacks_left = [m for m in self.fallbacks if m is not self.model]
        _bus.emit({"type": "agent.start", "session_id": self.session.id})
        self._note("run_start")

    def _finish(self, error: Optional[BaseException] = None) -> None:
        """Record the outcome from the driver's own error, never from ambient exc_info."""
        session = self.session
        if error is None:
            session.outcome, session.state = "completed", "done"
        elif isinstance(error, Pause):
            session.outcome = session.state = "paused"
        elif isinstance(error, (asyncio.CancelledError, GeneratorExit)):
            session.outcome = session.state = "cancelled"
        elif isinstance(error, BudgetExceeded):
            session.outcome = session.state = "exhausted"
        else:
            session.outcome = session.state = "failed"
        outcome = session.outcome
        self._release(self.model)
        _bus.emit({"type": "agent.end", "session_id": self.session.id})
        failed = error is not None and not isinstance(error, Pause)
        detail = {"error": type(error).__name__, "detail": str(error)} if failed else {}
        self.spent["seconds"] = round(time.monotonic() - self._started, 3)
        self._note("run_end", outcome=outcome, spent=dict(self.spent), **detail)
        journal = _journal.current(self)
        if journal is not None and journal.snapshots:
            journal.record("session_snapshot", session=self.session.to_dict())

    def _release(self, model) -> None:
        """Hand the model back as found: its own instructions and no extension tools.

        Otherwise the next Agent built on this Model would read this agent's composed
        instructions as its base and inherit another session's extension text.
        """
        managed = bool(getattr(self, "extensions", ())) or getattr(self, "_owns_instructions", False)
        if managed and not self._text_mode:
            model.instructions = self._base_instructions
        names = self._extension_names & self._managed_names
        if names and hasattr(model, "unbind_tools"):
            model.unbind_tools(*names)
        self._managed_names = self._managed_names - names
        model._agent_run = None
        if self.journal is not None:
            model.journal = self._model_journal

    def _add_user(self, prompt: Optional[str], role: str, images=None, audio=None) -> None:
        if prompt is not None or images or audio:
            created = datetime.now().astimezone(timezone.utc)
            self._note("input", prompt=prompt, role=role, **media_refs(images, audio))
            self.session.history.add(
                UserMem(
                    message=prompt or "",
                    role=role,
                    created=created,
                    content=media_content(images, audio),
                )
            )

    def _spend(self, memory=None, tool_calls: int = 0) -> None:
        """Add one model response or tool batch to the run's totals, then enforce the budget."""
        spent = self.spent
        if memory is not None:
            spent["model_calls"] += 1
            for name in ("input_tokens", "output_tokens", "cached_tokens"):
                spent[name] += getattr(memory, name, None) or 0
            prices = getattr(self.budget, "prices", None) or getattr(_journal.current(self), "prices", None)
            cost = prices.cost(getattr(self.model, "model", None), memory) if prices else None
            if cost is not None:
                spent["cost"] = (spent["cost"] or 0.0) + cost
        spent["tool_calls"] += tool_calls
        self._check_budget()

    def _check_budget(self) -> None:
        self.spent["seconds"] = round(time.monotonic() - self._started, 3)
        if self.budget is not None:
            self.budget.check(self.spent)

    def _fall_back(self, error: BaseException) -> bool:
        """Move the run to the next fallback model after a model call failed with no output."""
        permanent = isinstance(error, (ValueError, TypeError)) or not isinstance(error, Exception)
        if permanent or not self._fallbacks_left:
            return False
        source, target = self.model, self._fallbacks_left.pop(0)
        self._switch(target)
        self._prepare_turn()
        self.notify("fallback", getattr(source, "model", None), getattr(target, "model", None))
        self._note("fallback", error=type(error).__name__, detail=str(error),
                   source=getattr(source, "model", None), target=getattr(target, "model", None))
        return True

    def _paused(self):
        """The response waiting on a person, recorded in the ledger and journal."""
        memory = paused_memory(self)
        self._note("paused", **(memory.paused or {}))
        return memory

    def _flush(self) -> None:
        """Deliver events queued by notify(); also runs when a tool batch failed."""
        while self._outbox:
            event, args = self._outbox.pop(0)
            _journal.record("event", self, name=event, args=list(args))
            self.events.emit(event, *args)

    async def _aflush(self) -> None:
        while self._outbox:
            event, args = self._outbox.pop(0)
            _journal.record("event", self, name=event, args=list(args))
            await self.events.aemit(event, *args)
