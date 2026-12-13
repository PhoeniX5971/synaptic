"""Run lifecycle: explicit outcomes, model hand-back and queued-event delivery."""

import asyncio
from datetime import datetime, timezone
from typing import Optional

from ..core.base import UserMem
from ..core.base.content import media_content
from ..journal import _journal
from ..logging import _bus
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

    def _start(self) -> None:
        if self.session.state == "running":
            raise RuntimeError("Session is 'running'")
        self._claim(self.model)
        self.session.state = "running"
        self.model.history = self.session.history
        self.session.extensions.pop("final", None)  # A result belongs to the run that made it.
        _bus.emit({"type": "agent.start", "session_id": self.session.id})
        self._note("run_start")

    def _finish(self, error: Optional[BaseException] = None) -> None:
        """Record the outcome from the driver's own error, never from ambient exc_info."""
        session = self.session
        if error is None:
            session.outcome, session.state = "completed", "done"
        elif isinstance(error, (asyncio.CancelledError, GeneratorExit)):
            session.outcome = session.state = "cancelled"
        elif isinstance(error, BudgetExceeded):
            session.outcome = session.state = "exhausted"
        else:
            session.outcome = session.state = "failed"
        outcome = session.outcome
        self._release(self.model)
        _bus.emit({"type": "agent.end", "session_id": self.session.id})
        detail = {} if error is None else {"error": type(error).__name__, "detail": str(error)}
        self._note("run_end", outcome=outcome, **detail)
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
