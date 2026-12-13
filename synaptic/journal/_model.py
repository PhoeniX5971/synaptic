"""Model-call entries, written by the runner that every provider goes through."""

import time
from contextlib import contextmanager
from typing import Any, Optional

from ._journal import Journal, _scoped, current


def request(model, call_id, operation, prompt, role, images, audio, kwargs) -> Optional[Journal]:
    """Record what is about to be sent; returns the journal to use for the outcome."""
    journal = current(model)
    if journal is None:
        return None
    llm = getattr(model, "llm", None)
    history = getattr(model, "history", None)
    data: dict[str, Any] = {
        "model_call_id": call_id,
        "operation": operation,
        "provider": str(getattr(model, "provider", "")),
        "model": getattr(model, "model", None),
        "prompt": prompt,
        "role": role,
        "instructions": getattr(model, "instructions", ""),
        "tools": [tool.name for tool in getattr(llm, "synaptic_tools", ())],
        "params": {
            "temperature": getattr(model, "temperature", None),
            "max_tokens": getattr(model, "max_tokens", None),
            **kwargs,
        },
        "images": len(images or ()),
        "audio": len(audio or ()),
        "context_entries": len(getattr(history, "entries", ())),
    }
    if journal.context == "full" and history is not None:
        from ..core.base._history_io import encode

        data["context"] = [encode(memory) for memory in history.effective_mems()]
    journal.record("model_request", **data)
    return journal


def chunk(journal: Optional[Journal], call_id: str, text: str) -> None:
    if journal is not None and journal.chunks:
        journal.record("model_chunk", model_call_id=call_id, text=text)


def response(journal: Optional[Journal], call_id, memory, started, first=None, model=None) -> None:
    if journal is None:
        return
    name = getattr(model, "model", None)
    cost = journal.prices.cost(name, memory) if journal.prices is not None else None
    journal.record(
        "model_response",
        model_call_id=call_id,
        message=memory.message,
        reasoning=memory.reasoning,
        tool_calls=list(memory.tool_calls),
        input_tokens=memory.input_tokens,
        output_tokens=memory.output_tokens,
        reasoning_tokens=memory.reasoning_tokens,
        cached_tokens=memory.cached_tokens,
        cache_write_tokens=memory.cache_write_tokens,
        model=name,
        cost=cost,
        finish_reason=memory.finish_reason,
        latency_ms=int((time.monotonic() - started) * 1000),
        first_chunk_ms=None if first is None else int((first - started) * 1000),
        extensions=dict(memory.extensions),
    )


def failure(journal: Optional[Journal], call_id, error, started, partial: str = "") -> None:
    if journal is not None:
        journal.record(
            "model_error",
            model_call_id=call_id,
            error=type(error).__name__,
            detail=str(error),
            partial=partial,
            latency_ms=int((time.monotonic() - started) * 1000),
        )


@contextmanager
def using(journal: Optional[Journal]):
    """Make a model's journal the scoped one while its one-shot tools run."""
    if journal is None:
        yield
        return
    token = _scoped.set(journal)
    try:
        yield
    finally:
        _scoped.reset(token)
