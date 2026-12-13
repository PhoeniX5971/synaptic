"""Compaction as an agent extension: checked at every turn boundary, never mid tool batch."""

from typing import Any, Callable, Optional

from ..agent._extend import Extension
from ._policy import CompactionPolicy, CompactionRecord, SummaryFormat
from .compactor import Compactor


class Compaction(Extension):
    """Keep an agent's history within its model's window by summarizing the older part.

    Events on the agent: `compaction_start(info)`, then `compaction_end(record)`, or
    `compaction_failed(record)` when summarizing failed and the span was dropped instead.
    `on_record` receives every record, including the original memories, for storage.
    """

    name = "compaction"

    def __init__(
        self, summarizer: Any, policy: Optional[CompactionPolicy] = None, *,
        format: Optional[SummaryFormat] = None, prompt: Optional[str] = None,
        on_record: Optional[Callable[[CompactionRecord], None]] = None,
    ) -> None:
        self.compactor = Compactor(summarizer, policy, format=format, prompt=prompt)
        self.on_record = on_record
        self._requested: Optional[tuple] = None

    def attach(self, agent) -> None:
        if self.compactor.summarizer in (agent.model, *getattr(agent, "fallbacks", ())):
            raise ValueError("Give Compaction its own Model; the agent's is busy when compaction runs")
        super().attach(agent)

    def request(self, focus: Optional[str] = None) -> None:
        """Compact at the next turn boundary whatever the size; safe from another task."""
        self._requested = (focus,)

    def _plan(self):
        """(focus, start info) when a compaction should run now, else None."""
        history, policy = self.agent.session.history, self.compactor.policy
        requested, self._requested = self._requested, None
        tokens = self.compactor.tokens(history)
        # After a compaction, wait for real growth: a history that cannot shrink must not loop.
        grown = tokens >= self.state.get("tokens_after", 0) + policy.min_gain
        if requested is None and not (tokens >= policy.trigger and grown):
            return None
        if not self.compactor.pending(history):
            return None
        info = {"history_tokens": tokens, "trigger_tokens": policy.trigger, "manual": requested is not None}
        return (requested[0] if requested else None), info

    def _done(self, record: Optional[CompactionRecord]) -> Optional[str]:
        """Bookkeeping after a compaction; returns the event to emit."""
        if record is None:
            return None
        self.state["tokens_after"] = record.tokens_after
        self.state["count"] = self.state.get("count", 0) + 1
        data = record.to_dict()  # Renamed where an entry already has a field of that name.
        data.update(compaction_id=data.pop("id"), outcome=data.pop("kind"), summarizer=data.pop("model"))
        self.agent._note("compaction", **data)
        if self.on_record is not None:
            self.on_record(record)
        return "compaction_failed" if record.error else "compaction_end"

    def before_turn(self) -> None:
        plan = self._plan()
        if plan is None:
            return
        self.agent.events.emit("compaction_start", plan[1])
        record = self.compactor.compact(self.agent.session.history, focus=plan[0], force=True)
        event = self._done(record)
        if event:
            self.agent.events.emit(event, record)

    async def abefore_turn(self) -> None:
        plan = self._plan()
        if plan is None:
            return
        await self.agent.events.aemit("compaction_start", plan[1])
        record = await self.compactor.acompact(self.agent.session.history, focus=plan[0], force=True)
        event = self._done(record)
        if event:
            await self.agent.events.aemit(event, record)

    def compact(self, focus: Optional[str] = None) -> None:
        """Compact now, between runs. During a run use `request()` instead."""
        self._idle()
        self.request(focus)
        self.before_turn()

    async def acompact(self, focus: Optional[str] = None) -> None:
        self._idle()
        self.request(focus)
        await self.abefore_turn()

    def _idle(self) -> None:
        if self.agent.session.state == "running":
            raise RuntimeError("The agent is running; use request() to compact at the next turn boundary")
