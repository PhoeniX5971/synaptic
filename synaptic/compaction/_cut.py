"""Where to cut: what is summarized and what stays word for word."""

from ..core.base import ResponseMem, UserMem
from ._policy import CompactionPolicy


def settled(memory) -> bool:
    """A response whose tool calls all have results and that is not waiting on anyone.

    A call and its result live in one memory, so cutting between memories never
    separates them; an unsettled response must simply stay in the kept part.
    """
    if not isinstance(memory, ResponseMem):
        return True
    waiting = memory.extensions.get("incomplete") or memory.extensions.get("paused")
    return not waiting and len(memory.tool_results) == len(memory.tool_calls)


def choose(entries: list, start: int, policy: CompactionPolicy) -> int:
    """Index of the first memory to keep; `start` when nothing can be summarized.

    Keeps about `keep_tokens` of the newest memories and always the newest one. Prefers
    to start the kept part at a user turn when that still keeps at least half of it.
    """
    if len(entries) <= start:
        return start
    last = len(entries) - 1
    limit = next((i for i in range(start, len(entries)) if not settled(entries[i])), last)
    sizes = [policy.count(memory) for memory in entries]
    cut, kept = len(entries), 0
    while cut > start and kept + sizes[cut - 1] <= policy.keep_tokens:
        cut -= 1
        kept += sizes[cut]
    cut = min(cut, last, limit)
    tail = sum(sizes[cut:])
    for index in range(cut, min(limit, last) + 1):
        if isinstance(entries[index], UserMem) and tail * 2 >= policy.keep_tokens:
            return max(index, start)
        tail -= sizes[index]
    return max(cut, start)
