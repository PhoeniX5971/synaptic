"""Assemble provider chunks consistently across model and agent invocation."""

from typing import Any

from .base import ResponseMem


TOKEN_FIELDS = (
    "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens",
)


class Completion:
    def __init__(self) -> None:
        self.text = ""
        self.reasoning = ""
        self.tool_calls: list[Any] = []
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.reasoning_tokens: int | None = None
        self.cached_tokens: int | None = None
        self.cache_write_tokens: int | None = None
        self.finish_reason: str | None = None
        self.extensions: dict[str, Any] = {}

    def add(self, chunk) -> None:
        reasoning = getattr(chunk, "reasoning", "") or ""
        if not chunk.is_final:
            self.text += chunk.text or ""
            self.reasoning += reasoning
        else:
            # Final text and reasoning are snapshots, not deltas. Support final-only adapters.
            self.text = self.text or chunk.text or ""
            self.reasoning = self.reasoning or reasoning
        if chunk.function_call and all(
            call.id != chunk.function_call.id for call in self.tool_calls
        ):
            self.tool_calls.append(chunk.function_call)
        for field in TOKEN_FIELDS + ("finish_reason",):
            value = getattr(chunk, field, None)
            if value is not None:
                setattr(self, field, value)
        self.extensions.update(getattr(chunk, "extensions", {}))

    def memory(self, created, tool_results=None) -> ResponseMem:
        return ResponseMem(
            message=self.text,
            created=created,
            tool_calls=self.tool_calls,
            tool_results=tool_results,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            cached_tokens=self.cached_tokens,
            cache_write_tokens=self.cache_write_tokens,
            reasoning=self.reasoning,
            finish_reason=self.finish_reason,
            extensions=dict(self.extensions),
        )
