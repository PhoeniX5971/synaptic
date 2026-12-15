"""Values passed between stages, and how an agent stage's result is read."""

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, Optional
from uuid import uuid4

from ..core.base import ResponseChunk
from ..logging import _bus


@dataclass
class Stage:
    """A step with its use of the run's shared context.

    prompt: builds the step's input from (state, context), instead of the previous output.
    save:   the context key (or attribute) that receives the step's output.
    """

    step: Any
    prompt: Optional[Callable] = None
    save: Optional[str] = None


def unwrap(step: Any) -> Stage:
    return step if isinstance(step, Stage) else Stage(step)


def wants_context(fn: Any) -> bool:
    """True when `fn` has a second positional parameter without a default."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) > 1 and positional[1].default is inspect.Parameter.empty


def with_context(fn: Any, context: Any) -> Any:
    """`fn` as a one-argument callable; the context is passed when `fn` asks for it."""
    if not wants_context(fn):
        return fn
    if inspect.iscoroutinefunction(fn):
        async def bound(value):
            return await fn(value, context)
        return bound
    return lambda value: fn(value, context)


def store(context: Any, key: str, value: Any) -> None:
    if hasattr(context, "__setitem__"):
        context[key] = value
    else:
        setattr(context, key, value)


def snapshot(context: Any) -> dict:
    """The journal's copy of the context, when it has content that JSON can hold."""
    data = context.model_dump(mode="json") if hasattr(context, "model_dump") else context
    try:
        return {"context": json.loads(json.dumps(data))} if data else {}
    except (TypeError, ValueError):
        return {}


def is_agent(step: Any) -> bool:
    return hasattr(step, "astream") and hasattr(step, "session")


def as_prompt(value: Any) -> str:
    """What an agent stage is asked: text as it is, anything else as JSON."""
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump_json"):
        return value.model_dump_json()
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def plain(value: Any) -> Any:
    """A value the journal can store."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return as_prompt(value)


def run_scope():
    """One run ID for every stage, unless a surrounding run already set one."""
    known = _bus._correlation.get().get("run_id")
    return _bus.current().scope(**({} if known else {"run_id": uuid4().hex}))


class Waiting:
    def __init__(self, info: dict):
        self.info = info


def memory_result(memory: Any) -> Any:
    if getattr(memory, "paused", None):
        return Waiting(memory.paused)
    output = getattr(memory, "output", None)
    return memory.message if output is None else output


def chunk_result(chunk: ResponseChunk, text: Any) -> Any:
    if "paused" in chunk.extensions:
        return Waiting(chunk.extensions["paused"])
    return chunk.extensions["output"] if "output" in chunk.extensions else (text or chunk.text)
