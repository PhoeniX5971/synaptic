"""The text a summarizer reads: one block per memory, long tool results clipped."""

import json
from typing import Iterator, List

from ..core.base import ResponseMem
from ._policy import CompactionPolicy


def clip(text: str, tokens: int) -> str:
    limit = max(1, tokens) * 4
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[... {len(text) - limit} more characters not shown]"


def _json(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def render(memory, policy: CompactionPolicy) -> str:
    lines = [f"[{memory.role}]"]
    if memory.message:
        lines.append(memory.message)
    for block in memory.content:
        if getattr(block, "uri", None):
            lines.append(f"[{block.kind}: {block.uri}]")
    if isinstance(memory, ResponseMem):
        results = {r.get("call_id"): r for r in memory.tool_results if isinstance(r, dict)}
        for index, call in enumerate(memory.tool_calls):
            lines.append(f"[tool call] {call.name}({_json(call.args)})")
            result = results.get(call.id)
            if result is None and index < len(memory.tool_results):
                result = memory.tool_results[index]
            if isinstance(result, dict):
                failed = "error" in result
                body = _json(result.get("error" if failed else "result"))
                label = "tool error" if failed else "tool result"
                lines.append(f"[{label}] {call.name}: {clip(body, policy.result_clip_tokens)}")
    return "\n".join(lines)


def chunks(memories: List, policy: CompactionPolicy) -> Iterator[str]:
    """Transcript pieces no larger than the summarizer's input budget, on memory boundaries."""
    piece: List[str] = []
    size = 0
    for memory in memories:
        text = clip(render(memory, policy), policy.chunk)
        cost = len(text) // 4 + 1
        if piece and size + cost > policy.chunk:
            yield "\n\n".join(piece)
            piece, size = [], 0
        piece.append(text)
        size += cost
    if piece:
        yield "\n\n".join(piece)
