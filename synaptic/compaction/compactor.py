"""Replace the older part of a History with one summary, keeping the newest part as is."""

from typing import Any, Optional

from ..core.base import History, ResponseMem, UserMem
from . import _summarize
from ._cut import choose
from ._policy import STALE, CompactionPolicy, CompactionRecord, SummaryFormat, record_id
from ._transcript import chunks, clip


class Compactor:
    """Summarizing compaction for any History, with or without an agent.

    `summarizer` is a Model of its own, an object with `summarize(transcript, previous,
    *, max_tokens, focus)`, or a callable with that signature; it may be async.
    """

    def __init__(
        self, summarizer: Any, policy: Optional[CompactionPolicy] = None, *,
        format: Optional[SummaryFormat] = None, prompt: Optional[str] = None,
    ) -> None:
        self.summarizer, self.policy = summarizer, policy or CompactionPolicy()
        self.format, self.prompt = format or SummaryFormat(), prompt or _summarize.PROMPT

    def tokens(self, history: History) -> int:
        """Current context size as the policy counts it."""
        return self.policy.total(history.entries)

    def _span(self, history: History):
        """(existing summary memory or None, first index to summarize, first index to keep)."""
        entries = history.entries
        old = entries[0] if entries and self.format.is_summary(entries[0]) else None
        start = 1 if old is not None else 0
        return old, start, choose(entries, start, self.policy)

    def pending(self, history: History) -> int:
        """How many memories a compaction would cover now; 0 means there is nothing to do."""
        _, start, cut = self._span(history)
        return cut - start

    def _steps(self, history: History, focus, force):
        """The compaction, written once; yields (transcript, previous) for the driver to summarize."""
        before = self.tokens(history)
        old, start, cut = self._span(history)
        if cut <= start or (not force and before < self.policy.trigger):
            return None
        entries = history.entries
        span, tail = entries[start:cut], entries[cut:]
        previous = self.format.unwrap(old) if old is not None else None
        summary, error = previous, None
        try:
            for transcript in chunks(span, self.policy):
                text = yield transcript, summary
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("The summarizer returned no text")
                summary = clip(text.strip(), self.policy.summary_max_tokens)
        except Exception as failure:  # Compaction must not fail the run: drop the span instead.
            summary, error = previous, f"{type(failure).__name__}: {failure}"
        if error is not None:
            head = [old] if old is not None else []  # The earlier summary stays, untouched.
        else:
            head = [UserMem(self.format.wrap(summary or ""), span[-1].created, self.format.role)]
        for memory in tail:
            if isinstance(memory, ResponseMem) and memory.input_tokens is not None:
                memory.extensions[STALE] = True
        history.entries = head + tail
        for memory in head:
            history._retain(memory)
        kind = "summary" if error is None else "truncated"
        return CompactionRecord(
            id=record_id(kind, len(span), summary), kind=kind, summary=summary, covered=len(span),
            tokens_before=before, tokens_after=self.tokens(history), error=error, focus=focus,
            model=getattr(self.summarizer, "model", None) if error is None else None,
            removed=tuple(span),
        )

    def _args(self, step, focus):
        transcript, previous = step
        return (self.summarizer, self.prompt, transcript, previous, self.policy.summary_max_tokens, focus)

    def compact(
        self, history: History, *, focus: Optional[str] = None, force: bool = False
    ) -> Optional[CompactionRecord]:
        """Compact if due (or `force`); returns the record, or None when nothing was done."""
        steps = self._steps(history, focus, force)
        try:
            step = next(steps)
            while True:
                try:
                    reply = _summarize.summarize(*self._args(step, focus))
                except Exception as failure:
                    step = steps.throw(failure)
                else:
                    step = steps.send(reply)
        except StopIteration as done:
            return done.value

    async def acompact(
        self, history: History, *, focus: Optional[str] = None, force: bool = False
    ) -> Optional[CompactionRecord]:
        steps = self._steps(history, focus, force)
        try:
            step = next(steps)
            while True:
                try:
                    reply = await _summarize.asummarize(*self._args(step, focus))
                except Exception as failure:
                    step = steps.throw(failure)
                else:
                    step = steps.send(reply)
        except StopIteration as done:
            return done.value
