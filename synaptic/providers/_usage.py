"""Token counts normalised across providers.

`output_tokens` counts every generated token billed as output, reasoning included.
`reasoning_tokens` is the part of it spent on reasoning, or None when the provider does
not report it separately. `input_tokens` counts every input token, cached or not;
`cached_tokens` is the part read from the provider's prompt cache and
`cache_write_tokens` the part written to it (None when not reported).

`chat`, `gemini` and `xai` return input, output and reasoning counts; the `*_fields`
functions return all five as keyword arguments for ResponseMem and ResponseChunk.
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


def _fields(counts: Counts, cached: Any = None, written: Any = None) -> dict[str, Any]:
    return {
        "input_tokens": counts[0],
        "output_tokens": counts[1],
        "reasoning_tokens": counts[2],
        "cached_tokens": cached,
        "cache_write_tokens": written,
    }


def chat_fields(usage: Any) -> dict[str, Any]:
    """OpenAI-style: cached tokens are inside prompt_tokens (DeepSeek names them differently)."""
    cached = _get(_get(usage, "prompt_tokens_details"), "cached_tokens")
    if cached is None:
        cached = _get(usage, "prompt_cache_hit_tokens")
    return _fields(chat(usage), cached)


def gemini_fields(metadata: Any) -> dict[str, Any]:
    return _fields(gemini(metadata), _get(metadata, "cached_content_token_count"))


def xai_fields(usage: Any) -> dict[str, Any]:
    return _fields(xai(usage), _get(usage, "cached_prompt_text_tokens"))


def claude_fields(usage: Any, output: Any = None) -> dict[str, Any]:
    """Anthropic reports cache reads and writes outside input_tokens: add them back in."""
    base = _get(usage, "input_tokens")
    read = _get(usage, "cache_read_input_tokens")
    written = _get(usage, "cache_creation_input_tokens")
    total = base if base is None else base + (read or 0) + (written or 0)
    produced = output if output is not None else _get(usage, "output_tokens")
    return _fields((total, produced, None), read, written)
