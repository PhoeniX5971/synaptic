import base64
from datetime import datetime, timezone
from typing import Any, Iterator, List, Optional, Tuple

from google.cloud.aiplatform_v1beta1.types import content as _proto
from vertexai.generative_models import Content, GenerationConfig, Part

from ...core.base import ResponseFormat, ResponseMem
from ...core.tool import ToolCall
from ...core.base.content import references, message_text
from .._results import tool_response
from .. import _usage
from .._signatures import pack, unpack

SIGNATURES = "vertex_thought_signatures"
# Older SDK releases predate thought signatures and reject the unknown field.
_SIGNED = "thought_signature" in _proto.Part.meta.fields


def history_contents(history, role_map) -> List[Content]:
    contents: list[Content] = []
    if history is None:
        return contents
    for mem in history.effective_mems():
        if isinstance(mem, ResponseMem) and mem.tool_calls:
            contents.append(
                Content(
                    role="model",
                    parts=[Part.from_text(message_text(mem) or "")]
                    + [
                        _call_part(call, signature)
                        for call, signature in zip(mem.tool_calls, unpack(mem, SIGNATURES))
                    ],
                )
            )
            response_parts = []
            for call, result in zip(mem.tool_calls, mem.tool_results or []):
                response_parts.append(
                    Part.from_function_response(name=call.name, response=tool_response(result))
                )
            if response_parts:
                contents.append(Content(role="user", parts=response_parts))
        else:
            contents.append(
                Content(
                    role=role_map.get(mem.role, "user"),
                    parts=[Part.from_text(message_text(mem))]
                    + audio_parts(references(mem, "audio")),
                )
            )
    return contents


def _call_part(call: ToolCall, signature: Optional[bytes]) -> Part:
    data: dict = {"function_call": {"name": call.name, "args": call.args}}
    if signature and _SIGNED:
        data["thought_signature"] = base64.b64encode(signature).decode("ascii")
    return Part.from_dict(data)


def read_parts(candidate) -> Iterator[Tuple[str, Any, Optional[bytes]]]:
    """Yield ("text" | "reasoning", str, None) and ("call", ToolCall, signature) per part.

    The SDK raises when `.text` is read on a function-call part, so each part is told
    apart by the field that is actually set.
    """
    content = getattr(candidate, "content", None)
    for part in getattr(content, "parts", None) or []:
        raw = part._raw_part
        if "function_call" in raw:
            call = part.function_call
            signature = getattr(raw, "thought_signature", b"") or None
            yield "call", ToolCall(name=call.name, args=dict(call.args) or {}), signature
        elif "text" in raw and raw.text:
            yield ("reasoning" if getattr(raw, "thought", False) else "text"), raw.text, None


def audio_parts(audio: Optional[List[str]]) -> List[Part]:
    parts = []
    for src in audio or []:
        from .._media import read_media

        data, mime = read_media(src)
        parts.append(
            Part.from_data(
                data=data,
                mime_type=mime if mime and mime.startswith("audio/") else "audio/mpeg",
            )
        )
    return parts


def generation_config(
    response_format: ResponseFormat, temperature: float, max_tokens=1024, schema=None
) -> GenerationConfig:
    if hasattr(schema, "model_json_schema"):
        schema = schema.model_json_schema()
    mime = "application/json" if response_format == ResponseFormat.JSON else "text/plain"
    return GenerationConfig(
        temperature=temperature,
        response_mime_type=mime,
        max_output_tokens=max_tokens,
        response_schema=schema if response_format == ResponseFormat.JSON else None,
    )


def response_mem(response) -> ResponseMem:
    created = datetime.now().astimezone(timezone.utc)
    message = reasoning = ""
    calls: List[ToolCall] = []
    signatures: dict = {}
    for kind, value, signature in read_parts(response.candidates[0]) if response.candidates else ():
        if kind == "call":
            calls.append(value)
            signatures[value.id] = signature
        elif kind == "reasoning":
            reasoning += value
        else:
            message += value
    um = getattr(response, "usage_metadata", None)
    return ResponseMem(
        message=message,
        created=created,
        tool_calls=calls,
        **_usage.gemini_fields(um),
        reasoning=reasoning,
        extensions={SIGNATURES: pack(signatures)},
        finish_reason=str(response.candidates[0].finish_reason)
        if response.candidates
        else None,
    )
