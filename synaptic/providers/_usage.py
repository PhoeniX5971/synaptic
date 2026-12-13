"""Token counts normalised across providers.

`output_tokens` counts every generated token billed as output, reasoning included.
`reasoning_tokens` is the part of it spent on reasoning, or None when the provider does
not report it separately. Each function returns input, output and reasoning counts.
"""

from typing import Any, Optional, Tuple

Counts = Tuple[Optional[int], Optional[int], Optional[int]]


def _get(source: Any, name: str) -> Any:
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def chat(usage: Any) -> Counts:
    """OpenAI-style usage: completion_tokens already includes reasoning tokens."""
    details = _get(usage, "completion_tokens_details")
    return (
        _get(usage, "prompt_tokens"),
        _get(usage, "completion_tokens"),
        _get(details, "reasoning_tokens"),
    )


def gemini(metadata: Any) -> Counts:
    """Gemini reports thinking as thoughts_token_count, outside candidates_token_count."""
    candidates = _get(metadata, "candidates_token_count")
    thoughts = _get(metadata, "thoughts_token_count")
    output = candidates if not thoughts else (candidates or 0) + thoughts
    return _get(metadata, "prompt_token_count"), output, thoughts


def xai(usage: Any) -> Counts:
    """xAI reports reasoning_tokens beside completion_tokens.

    Its documented examples count reasoning outside completion tokens; it is added only
    when this response's total confirms that, so it is never counted twice.
    """
    prompt = _get(usage, "prompt_tokens")
    completion = _get(usage, "completion_tokens")
    reasoning = _get(usage, "reasoning_tokens")
    total = _get(usage, "total_tokens")
    separate = bool(reasoning) and None not in (prompt, completion, total)
    if separate and prompt + completion + reasoning == total:
        completion += reasoning
    return prompt, completion, reasoning
