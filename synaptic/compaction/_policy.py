"""What to compact and when: the policy, the summary's shape, the record and token counts."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

from ..core.base import Memory, ResponseMem, UserMem
from ..core.base._history_io import encode

STALE = "usage_stale"  # On a kept response: its token counts describe the context before compaction.


@dataclass(frozen=True)
class SummaryFormat:
    """How the summary is stored in history. The prefix is also how it is recognised later."""

    role: str = "user"
    prefix: str = (
        "The earlier part of this conversation was compacted to save space. "
        "Summary of everything before this point:"
    )
    open: str = "<summary>"
    close: str = "</summary>"

    def wrap(self, summary: str) -> str:
        return f"{self.prefix}\n{self.open}\n{summary}\n{self.close}"

    def is_summary(self, memory: Any) -> bool:
        return type(memory) is UserMem and (memory.message or "").startswith(self.prefix)

    def unwrap(self, memory: Any) -> str:
        body = memory.message[len(self.prefix):].strip()
        if body.startswith(self.open) and body.endswith(self.close):
            body = body[len(self.open): len(body) - len(self.close)]
        return body.strip()


@dataclass(frozen=True)
class CompactionPolicy:
    """Sizes are in tokens. Set `context_window` to the model's; the default is a safe guess.

    Compaction is due at `trigger_tokens`, or when that is None at `trigger_fraction` of
    the window left after `reply_reserve`. The newest `keep_tokens` stay word for word.
    """

    context_window: int = 128_000
    trigger_fraction: float = 0.75
    reply_reserve: int = 8_000
    trigger_tokens: Optional[int] = None
    keep_tokens: int = 20_000
    summary_max_tokens: int = 12_000
    result_clip_tokens: int = 4_000  # Per tool result, in what the summarizer reads.
    chunk_tokens: Optional[int] = None  # Summarizer input per call; default half the window.
    min_gain_tokens: Optional[int] = None  # Growth required before compacting again.
    count_tokens: Optional[Callable[[Memory], int]] = None

    def __post_init__(self) -> None:
        if not 0 < self.trigger_fraction <= 1 or self.keep_tokens < 0 or self.trigger < 1:
            raise ValueError("Invalid compaction policy sizes")
        if self.keep_tokens >= self.trigger:
            raise ValueError("keep_tokens must be smaller than the trigger")

    @property
    def trigger(self) -> int:
        if self.trigger_tokens is not None:
            return self.trigger_tokens
        return int((self.context_window - self.reply_reserve) * self.trigger_fraction)

    @property
    def chunk(self) -> int:
        return self.chunk_tokens or max(1_000, self.context_window // 2)

    @property
    def min_gain(self) -> int:
        return self.min_gain_tokens if self.min_gain_tokens is not None else self.trigger // 10

    def count(self, memory: Memory) -> int:
        """Tokens one memory occupies: the consumer's counter, or about four characters each."""
        if self.count_tokens is not None:
            return int(self.count_tokens(memory))
        return len(json.dumps(encode(memory), ensure_ascii=False, default=str)) // 4 + 1

    def total(self, entries: list) -> int:
        """Context size: the provider's own count at the latest usable response, plus what
        was added since; an estimate when no response has one."""
        for index in range(len(entries) - 1, -1, -1):
            memory = entries[index]
            usable = isinstance(memory, ResponseMem) and memory.input_tokens is not None
            if usable and not memory.extensions.get(STALE):
                results = len(json.dumps(memory.tool_results, ensure_ascii=False, default=str)) // 4
                later = sum(self.count(entry) for entry in entries[index + 1:])
                return memory.input_tokens + (memory.output_tokens or 0) + results + later
        return sum(self.count(entry) for entry in entries)


@dataclass(frozen=True)
class CompactionRecord:
    """One compaction. `removed` holds the original memories; storing them is up to you."""

    id: str
    kind: str  # "summary", or "truncated" when summarizing failed and the span was dropped
    summary: Optional[str]
    covered: int
    tokens_before: int
    tokens_after: int
    model: Optional[str] = None
    error: Optional[str] = None
    focus: Optional[str] = None
    removed: Tuple[Memory, ...] = field(default=(), compare=False, repr=False)

    def to_dict(self, removed: bool = False) -> dict:
        data = {name: getattr(self, name) for name in (
            "id", "kind", "summary", "covered", "tokens_before", "tokens_after", "model", "error", "focus")}
        if removed:
            data["removed"] = [encode(memory) for memory in self.removed]
        return data


def record_id(kind: str, covered: int, summary: Optional[str]) -> str:
    return hashlib.sha256(f"{kind}:{covered}:{summary}".encode()).hexdigest()[:16]
