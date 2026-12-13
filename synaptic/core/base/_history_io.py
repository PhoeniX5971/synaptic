"""Versioned context and independently retained recovery/attempt evidence."""

import copy
from datetime import datetime
from .content import ContentBlock
from ..tool import ToolCall
from ._results import correlate, indexed_results


def encode(memory):
    entry = {
        "message": memory.message,
        "role": memory.role,
        "created": memory.created.isoformat()
        if isinstance(memory.created, datetime)
        else memory.created,
        "content": [block.to_dict() for block in memory.content],
    }
    if hasattr(memory, "tool_calls"):
        entry.update(
            tool_calls=[
                {"name": call.name, "args": copy.deepcopy(call.args), "id": call.id}
                for call in memory.tool_calls
            ],
            tool_results=copy.deepcopy(memory.tool_results),
            input_tokens=memory.input_tokens,
            output_tokens=memory.output_tokens,
            finish_reason=memory.finish_reason,
            extensions=copy.deepcopy(memory.extensions),
        )
        for name in ("reasoning_tokens", "cached_tokens", "cache_write_tokens"):
            if getattr(memory, name) is not None:  # Written only when known.
                entry[name] = getattr(memory, name)
        if memory.reasoning:
            entry["reasoning"] = memory.reasoning
    return entry


def serialize(history):
    limit = {} if history.archive_limit is None else {"archive_limit": history.archive_limit}
    return {
        "version": 1,
        "size": history.size,
        **limit,
        "entries": [encode(memory) for memory in history.entries],
        # Active context already encodes the same object; don't restore a stale second copy.
        "recovery": [
            encode(memory) for memory in history.recovery if memory not in history.entries
        ],
        "failed_attempts": [encode(memory) for memory in history.failed_attempts],
    }


def decode(raw):
    from .memory import ResponseMem, UserMem

    entry = copy.deepcopy(raw)
    entry["content"] = tuple(ContentBlock(**block) for block in entry.get("content", []))
    if isinstance(entry.get("created"), str):
        entry["created"] = datetime.fromisoformat(entry["created"])
    if "tool_calls" in entry:
        entry["tool_calls"] = [ToolCall(**call) for call in entry["tool_calls"]]
        memory = ResponseMem(**entry)
        known = indexed_results(memory, memory.tool_results, complete=False)
        memory.tool_results = [known[call.id] for call in memory.tool_calls if call.id in known]
        return memory
    return UserMem(**entry)


def deserialize(data):
    from .memory import History, ResponseMem

    if data.get("version") != 1:
        raise ValueError("Unsupported history serialization version")
    history = History(
        [decode(raw) for raw in data["entries"]],
        size=data.get("size", 10),
        archive_limit=data.get("archive_limit"),
    )
    for raw in data.get("recovery", []):
        history._retain(decode(raw))
    for raw in data.get("failed_attempts", []):
        memory = decode(raw)
        if not isinstance(memory, ResponseMem):
            raise ValueError("Failed generation attempts must be response records")
        history.failed_attempts.append(memory)
    return history


def from_exchanges(cls, exchanges, size, room, options):
    """Entries for each pair in order; an empty question or answer adds no entry.

    Without `size`, the window holds every entry plus `room` more before trimming.
    """
    from .memory import ResponseMem, UserMem

    entries: list = []
    for question, answer in exchanges:
        if question:
            entries.append(UserMem(question, None))
        if answer:
            entries.append(ResponseMem(answer, None))
    if room < 0:
        raise ValueError("room must be nonnegative")
    window = size if size is not None else max(1, len(entries) + room)
    return cls(entries, size=window, **options)
