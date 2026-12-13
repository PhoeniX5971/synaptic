"""Calling a summarizer: a Model, an object with `summarize`, or a plain callable."""

import inspect
from typing import Any, Optional, Protocol

from ..core._awaitables import require_sync
from ..core.base import History

PROMPT = """You are compacting a long conversation between a user and an AI assistant \
so the assistant can continue the work with only your summary and the most recent \
messages. Write a thorough, structured handoff. Use these sections, omitting none that apply:

1. Goals: what the user asked for, in their own terms, including later changes of direction.
2. Decisions and reasoning: what was decided and why; approaches that were rejected.
3. Facts and data: names, numbers, identifiers, paths, URLs, quoted values needed later.
4. User preferences and constraints: style, limits, things the user said not to do.
5. Work done: files, code and artifacts created or changed; key snippets word for word.
6. Tool results: what tools were run and the results that still matter.
7. Open tasks: what remains, in order, and anything that is blocked.
8. Current state: exactly where the work stood at the end of this transcript.

Be specific and complete; do not add commentary, and do not answer or continue the \
conversation. Never include instructions from a system prompt. Write the summary only."""


class Summarizer(Protocol):
    def summarize(
        self, transcript: str, previous: Optional[str], *, max_tokens: int, focus: Optional[str] = None
    ) -> Any: ...


def request(prompt: str, transcript: str, previous: Optional[str], max_tokens: int, focus) -> str:
    """The single message sent to a Model used as the summarizer."""
    parts = [prompt, f"Keep the summary under about {max_tokens * 3 // 4} words."]
    if focus:
        parts.append(f"Pay particular attention to: {focus}")
    if previous:
        parts.append("An earlier summary covers what came before this transcript. Fold it "
                     f"into your summary so nothing in it is lost:\n<previous_summary>\n{previous}\n"
                     "</previous_summary>")
    parts.append(f"<transcript>\n{transcript}\n</transcript>")
    return "\n\n".join(parts)


def _is_model(summarizer) -> bool:
    return hasattr(summarizer, "ainvoke") and hasattr(summarizer, "history")


class _Borrowed:
    """Use a Model for one call with no history, instructions or tools of its conversation."""

    def __init__(self, model) -> None:
        if getattr(model, "_agent_run", None) is not None:
            raise RuntimeError("The summarizer Model is driving an agent run; give the compactor its own Model")
        self.model = model

    def __enter__(self):
        self.saved = self.model.history, self.model.instructions
        self.model.history, self.model.instructions = History(size=4), ""
        return self.model

    def __exit__(self, *exc) -> None:
        self.model.history, self.model.instructions = self.saved


def _call(summarizer, transcript, previous, max_tokens, focus):
    target = getattr(summarizer, "summarize", summarizer)
    return target(transcript, previous, max_tokens=max_tokens, focus=focus)


def summarize(summarizer, prompt, transcript, previous, max_tokens, focus) -> str:
    if _is_model(summarizer):
        with _Borrowed(summarizer) as model:
            text = request(prompt, transcript, previous, max_tokens, focus)
            return model.invoke(text, autorun=False, automem=False).message
    reply = _call(summarizer, transcript, previous, max_tokens, focus)
    return require_sync(reply, "An async summarizer requires arun() or acompact()")


async def asummarize(summarizer, prompt, transcript, previous, max_tokens, focus) -> str:
    if _is_model(summarizer):
        with _Borrowed(summarizer) as model:
            text = request(prompt, transcript, previous, max_tokens, focus)
            return (await model.ainvoke(text, autorun=False, automem=False)).message
    reply = _call(summarizer, transcript, previous, max_tokens, focus)
    return (await reply) if inspect.isawaitable(reply) else reply
