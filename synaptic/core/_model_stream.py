"""Stream bookkeeping, partial history and deferred tool effects."""

import asyncio
import time
from uuid import uuid4
from datetime import datetime, timezone
from typing import Optional
from ._completion import Completion
from . import _attempt
from ..logging import _bus
from ..journal import _model as _journal
from ._runner import _check, _ctx, run_tools_async, remember
from ._execution_state import ExecutionState, check_cancelled


async def astream(
    model,
    prompt: Optional[str],
    role: str = "user",
    images=None,
    audio=None,
    autorun: bool | None = None,
    automem: bool | None = None,
    abort=None,
    operation: str = "astream",
    **kwargs,
):
    """Stream one generation. `operation="ainvoke"` only changes diagnostics naming."""
    streaming, call_id = operation == "astream", uuid4().hex
    check_cancelled(abort)
    _check(model, operation, images, audio)
    if role not in ("user", "assistant", "system"):
        raise ValueError("Role must be one of 'user', 'assistant', or 'system'")

    if not hasattr(model.llm, "astream"):
        raise NotImplementedError("Underlying model does not implement astream()")

    _autorun = autorun if autorun is not None else model.autorun
    _automem = automem if automem is not None else model.automem

    if streaming and _bus.active():
        _bus.emit(
            {
                "type": "model.stream.start",
                "model_call_id": call_id,
                "provider": str(model.provider),
                "model": model.model,
                "prompt": prompt,
                "role": role,
                "context": _ctx(model),
            }
        )

    tools = list(getattr(model.llm, "synaptic_tools", ()))
    created = datetime.now().astimezone(timezone.utc)
    t0, first = time.monotonic(), None
    completion = Completion()
    journal = _journal.request(model, call_id, operation, prompt, role, images, audio, kwargs)

    _attempt.begin(model, prompt, role, images, audio)
    source = model.llm.astream(
        prompt=prompt, role=role, images=images, audio=audio, abort=abort, **kwargs
    )
    try:
        async for chunk in source:
            _attempt.observe(model)
            if abort and abort.is_set():
                raise asyncio.CancelledError()
            completion.add(chunk)
            first = first or time.monotonic()
            if not chunk.is_final and chunk.text:
                _journal.chunk(journal, call_id, chunk.text)
                if streaming and _bus.stream_chunks and _bus.active():
                    _bus.emit(
                        {"type": "model.stream.chunk", "model_call_id": call_id, "text": chunk.text}
                    )
            yield chunk
    except BaseException as error:
        partial = completion.memory(created)
        ExecutionState(partial, abort).interrupt(error)
        _journal.failure(journal, call_id, error, t0, completion.text)
        remember(model, partial, _automem, prompt, role, created, images, audio, t0)
        raise
    finally:
        close = getattr(source, "aclose", None)
        if close:
            await close()

    if _bus.active():
        # The end event stands alone: prompt and result together, no pairing by order.
        detail: dict = {"prompt": prompt, "role": role}
        if not streaming:
            detail["context"] = _ctx(model)
        _bus.emit(
            {
                "type": "model.stream.end" if streaming else "model.ainvoke",
                "model_call_id": call_id,
                "provider": str(model.provider),
                "model": model.model,
                **detail,
                "response": completion.text,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "reasoning_tokens": completion.reasoning_tokens,
                "cached_tokens": completion.cached_tokens,
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
        )

    final_mem = completion.memory(created)
    _journal.response(journal, call_id, final_mem, t0, first, model)
    remember(model, final_mem, _automem, prompt, role, created, images, audio, t0)
    with ExecutionState(final_mem, abort), _journal.using(journal):
        check_cancelled(abort)
        if _autorun and final_mem.tool_calls:
            await run_tools_async(
                tools,
                model.blacklist,
                final_mem.tool_calls,
                getattr(model, "executor", None),
                final_mem,
                abort,
            )
