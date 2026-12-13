"""Remember Claude's thinking blocks so tool-use turns replay the way Anthropic requires.

With extended thinking on, a later request must return the assistant's `thinking` and
`redacted_thinking` blocks unchanged, signatures included, in their original position.
The layout of each response is kept in `extensions`, so it survives history round-trips.
"""

from typing import Any, Dict, List, Optional

KEY = "claude_blocks"
_THINKING = ("thinking", "redacted_thinking")


def entry(block: Any) -> Optional[Dict[str, Any]]:
    """What to remember about one content block: thinking verbatim, the rest by position."""
    kind = getattr(block, "type", None)
    if kind == "thinking":
        return {
            "type": kind,
            "thinking": getattr(block, "thinking", "") or "",
            "signature": getattr(block, "signature", "") or "",
        }
    if kind == "redacted_thinking":
        return {"type": kind, "data": block.data}
    if kind == "text":
        return {"type": kind}
    if kind == "tool_use":
        return {"type": kind, "id": block.id}
    return None


class Layout:
    """Collects a response's block layout, from a whole reply or from stream events."""

    def __init__(self, blocks: Any = ()) -> None:
        self.entries: List[Dict[str, Any]] = []
        for block in blocks:
            self.start(block)

    def start(self, block: Any) -> None:
        item = entry(block)
        if item is not None:
            self.entries.append(item)

    def delta(self, delta: Any) -> None:
        """Apply a streamed `thinking_delta` or `signature_delta` to the open block."""
        if not self.entries or self.entries[-1]["type"] != "thinking":
            return
        kind = getattr(delta, "type", None)
        if kind == "thinking_delta":
            self.entries[-1]["thinking"] += delta.thinking
        elif kind == "signature_delta":
            self.entries[-1]["signature"] += delta.signature

    def extensions(self) -> Dict[str, Any]:
        """The `extensions` entry, present only when there is thinking to return."""
        if any(item["type"] in _THINKING for item in self.entries):
            return {KEY: self.entries}
        return {}


def replay(memory: Any, content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Put the remembered thinking blocks back around a turn's text and tool_use blocks."""
    saved = memory.extensions.get(KEY)
    if not saved:
        return content
    text = [block for block in content if block["type"] == "text"]
    calls = {block["id"]: block for block in content if block["type"] == "tool_use"}
    ordered: List[Dict[str, Any]] = []
    for item in saved:
        kind = item.get("type")
        if kind == "redacted_thinking" or (kind == "thinking" and item.get("signature")):
            ordered.append(dict(item))
        elif kind == "text" and text:
            ordered.append(text.pop(0))
        elif kind == "tool_use" and item.get("id") in calls:
            ordered.append(calls.pop(item["id"]))
    return ordered + text + list(calls.values())
