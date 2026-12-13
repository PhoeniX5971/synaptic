import json
from typing import Any, Dict, List

from ...core.base import ResponseMem
from ...core.base.content import references, message_text
from .._media import claude_content
from .._results import result_text, tool_value
from ._thinking import replay


def tool_id(turn_index: int, call_index: int) -> str:
    return f"toolu_{turn_index:03d}_{call_index:02d}"


def history_messages(history) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if history is None:
        return messages
    for turn_idx, memory in enumerate(history.effective_mems()):
        if isinstance(memory, ResponseMem) and memory.tool_calls:
            content: List[Dict[str, Any]] = []
            if message_text(memory):
                content.append({"type": "text", "text": message_text(memory)})
            for call_idx, call in enumerate(memory.tool_calls):
                content.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.args,
                    }
                )
            messages.append({"role": "assistant", "content": replay(memory, content)})
            results = getattr(memory, "tool_results", None) or []
            result_content: List[Dict[str, Any]] = []
            for call_idx, call in enumerate(memory.tool_calls):
                result = results[call_idx] if call_idx < len(results) else {}
                resp, failed = tool_value(result)
                block: Dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result_text(resp),
                }
                if failed:
                    block["is_error"] = True
                result_content.append(block)
            if result_content:
                messages.append({"role": "user", "content": result_content})
        else:
            role = "assistant" if memory.role == "assistant" else "user"
            messages.append(
                {
                    "role": role,
                    "content": claude_content(message_text(memory), references(memory, "image")),
                }
            )
    return messages


def schema_for(schema: Any) -> Any:
    if hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    return schema


def safe_json(data: str) -> Dict[str, Any]:
    from .._chat import arguments

    return arguments(data)


def cache_marks(params: Dict[str, Any]) -> None:
    """Add Anthropic cache breakpoints: after the tools, the system prompt and the last message.

    Anthropic caches only what is marked. Marking the end of each stable block lets the
    tool list, instructions and the conversation so far be reused on the next request.
    """
    mark = {"type": "ephemeral"}
    system = params.get("system")
    if isinstance(system, str) and system:
        params["system"] = [{"type": "text", "text": system, "cache_control": mark}]
    tools = params.get("tools")
    if tools:
        params["tools"] = [*tools[:-1], {**tools[-1], "cache_control": mark}]
    messages = params.get("messages")
    if messages:
        last = messages[-1]
        content = last.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}] if content else []
        if content:
            marked = [*content[:-1], {**content[-1], "cache_control": mark}]
            params["messages"] = [*messages[:-1], {**last, "content": marked}]
