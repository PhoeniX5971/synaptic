"""Values passed between stages, and how an agent stage's result is read."""

import json
from typing import Any
from uuid import uuid4

from ..core.base import ResponseChunk
from ..logging import _bus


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
