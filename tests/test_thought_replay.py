"""Provider reasoning state that must be sent back for tool use to keep working.

Claude wants its thinking blocks returned unchanged; Gemini wants each function call's
thought signature. Real SDK types and wire bodies; fixture responses, not live services.
"""

import asyncio
import base64
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import anthropic
import pytest

from synaptic import History, ResponseMem, ToolCall
from synaptic.providers._signatures import SKIP
from tests.test_prompt_cache import ahttp, claude

THINK = {"type": "thinking", "thinking": "Need the record first.", "signature": "sig-1"}
REDACTED = {"type": "redacted_thinking", "data": "opaque"}
LATER = {"type": "thinking", "thinking": "And the second one.", "signature": "sig-2"}
USE_A = {"type": "tool_use", "id": "toolu_a", "name": "lookup", "input": {}}
USE_B = {"type": "tool_use", "id": "toolu_b", "name": "lookup", "input": {}}
CONTENT = [THINK, REDACTED, {"type": "text", "text": "Checking."}, USE_A, LATER, USE_B]


def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def stream_events(content, usage):
    yield {"type": "message_start", "message": {"id": "msg", "type": "message", "role": "assistant",
                                                "model": "m", "content": [], "stop_reason": None, "usage": usage}}
    for index, block in enumerate(content):
        kind = block["type"]
        empty = {"thinking": {**block, "thinking": "", "signature": ""}, "text": {**block, "text": ""},
                 "tool_use": {**block, "input": {}}}.get(kind, block)
        yield {"type": "content_block_start", "index": index, "content_block": empty}
        if kind == "thinking":
            half = len(block["thinking"]) // 2
            for piece in (block["thinking"][:half], block["thinking"][half:]):
                yield {"type": "content_block_delta", "index": index,
                       "delta": {"type": "thinking_delta", "thinking": piece}}
            yield {"type": "content_block_delta", "index": index,
                   "delta": {"type": "signature_delta", "signature": block["signature"]}}
        elif kind == "text":
            yield {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": block["text"]}}
        elif kind == "tool_use":
            yield {"type": "content_block_delta", "index": index,
                   "delta": {"type": "input_json_delta", "partial_json": "{}"}}
        yield {"type": "content_block_stop", "index": index}
    yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}
    yield {"type": "message_stop"}


def thinking_claude(bodies):
    """A Claude model whose first reply thinks and calls two tools, then answers."""
    usage = {"input_tokens": 10, "output_tokens": 5}

    def handle(request):
        body = json.loads(request.content)
        bodies.append(body)
        first = len(bodies) == 1
        content = CONTENT if first else [{"type": "text", "text": "Done."}]
        if body.get("stream"):
            return ahttp.Response(200, headers={"content-type": "text/event-stream"},
                                  content=sse(stream_events(content, usage)))
        return ahttp.Response(200, json={"id": "msg", "type": "message", "role": "assistant", "model": "m",
                                         "content": content, "usage": usage,
                                         "stop_reason": "tool_use" if first else "end_turn"})

    subject = claude([])
    transport = ahttp.MockTransport(handle)
    subject.llm.client = anthropic.Anthropic(api_key="fixture", http_client=ahttp.Client(transport=transport))
    subject.llm.async_client = anthropic.AsyncAnthropic(
        api_key="fixture", http_client=ahttp.AsyncClient(transport=transport))
    return subject


async def drain(stream):
    return [chunk async for chunk in stream]


def answer_calls(history):
    turn = history.entries[-1]
    turn.tool_results = [{"name": c.name, "call_id": c.id, "result": "ok"} for c in turn.tool_calls]
    return turn


@pytest.mark.parametrize("streamed", [False, True])
def test_claude_thinking_blocks_return_unchanged_and_in_place_with_tool_results(streamed):
    from synaptic.providers.claude.helpers import history_messages

    bodies = []
    subject = thinking_claude(bodies)
    if streamed:
        asyncio.run(drain(subject.astream("go")))
    else:
        subject.invoke("go")
    turn = answer_calls(subject.history)
    assert [call.id for call in turn.tool_calls] == ["toolu_a", "toolu_b"]
    assert turn.reasoning == "Need the record first.And the second one."

    assert subject.invoke(None).message == "Done."
    assistant, results = bodies[1]["messages"][-2:]
    assert assistant == {"role": "assistant", "content": CONTENT}
    assert [block["tool_use_id"] for block in results["content"]] == ["toolu_a", "toolu_b"]

    # The blocks survive a history round-trip, so a restored session can continue.
    restored = History.from_dict(json.loads(json.dumps(subject.history.to_dict())))
    assert {"role": "assistant", "content": CONTENT} in history_messages(restored)


def test_claude_replay_skips_unsigned_thinking_and_leaves_plain_turns_alone():
    from synaptic.providers.claude._thinking import KEY, replay

    use = dict(USE_A)
    plain = ResponseMem(message="", created=None, tool_calls=[ToolCall("lookup", {}, id="toolu_a")])
    assert replay(plain, [use]) == [use]
    unsigned = ResponseMem(message="", created=None, tool_calls=plain.tool_calls, extensions={
        KEY: [{"type": "thinking", "thinking": "x", "signature": ""}, {"type": "tool_use", "id": "gone"}]})
    assert replay(unsigned, [use]) == [use]


def gemini_adapter(replies, seen):
    from synaptic.providers.gemini import GeminiAdapter
    from tests.test_provider_parity import options

    def generate(**kwargs):
        seen.append(kwargs["contents"])
        return replies[min(len(seen), len(replies)) - 1]

    async def stream(**kwargs):
        reply = generate(**kwargs)

        async def source():
            yield reply

        return source()

    client = NS(models=NS(generate_content=generate), aio=NS(models=NS(generate_content_stream=stream)))
    with patch("synaptic.providers.gemini.model.genai.Client", return_value=client):
        return GeminiAdapter(**options())


@pytest.mark.parametrize("streamed", [False, True])
def test_gemini_thought_signature_returns_on_the_call_it_came_with(streamed):
    from google.genai import types

    calls = [types.Part(function_call=types.FunctionCall(name="lookup", args={}), thought_signature=b"\x00sig\xff"),
             types.Part(function_call=types.FunctionCall(name="lookup", args={"n": 2}))]
    reply = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason="STOP", content=types.Content(parts=calls))])
    from synaptic.core._completion import Completion
    from synaptic.providers.gemini.helpers import history_contents

    adapter = gemini_adapter([reply], [])
    if streamed:
        completion = Completion()
        for chunk in asyncio.run(drain(adapter.astream("go"))):
            completion.add(chunk)
        memory = completion.memory(None)
    else:
        memory = adapter.invoke("go")
    memory.tool_results = [{"name": "lookup", "call_id": c.id, "result": "ok"} for c in memory.tool_calls]
    restored = History.from_dict(json.loads(json.dumps(History([memory]).to_dict())))
    model_turn = history_contents(restored, {})[0]
    assert [part.thought_signature for part in model_turn.parts] == [b"\x00sig\xff", None]


def test_gemini_marks_calls_made_elsewhere_so_a_handoff_is_not_rejected():
    from synaptic.providers.gemini.helpers import history_contents

    foreign = ResponseMem(message="", created=None,
                          tool_calls=[ToolCall("lookup", {}), ToolCall("lookup", {"n": 2})],
                          tool_results=[{"name": "lookup", "result": "a"}, {"name": "lookup", "result": "b"}])
    parts = history_contents(History([foreign]), {})[0].parts
    assert [part.thought_signature for part in parts] == [SKIP, None]


def test_vertex_reads_function_call_parts_and_replays_their_signatures():
    from vertexai.generative_models import GenerationResponse
    from synaptic.providers.vertex.helpers import history_contents, response_mem

    signature = base64.b64encode(b"\x00sig\xff").decode()
    memory = response_mem(GenerationResponse.from_dict({"candidates": [{"finish_reason": "STOP", "content": {
        "role": "model", "parts": [
            {"text": "Plan it.", "thought": True}, {"text": "Looking."},
            {"function_call": {"name": "lookup", "args": {"n": 1}}, "thought_signature": signature},
            {"function_call": {"name": "lookup", "args": {}}}]}}]}))
    assert (memory.message, memory.reasoning) == ("Looking.", "Plan it.")
    assert [(call.name, call.args) for call in memory.tool_calls] == [("lookup", {"n": 1}), ("lookup", {})]
    memory.tool_results = [{"name": "lookup", "result": "ok"}, {"name": "lookup", "result": "ok"}]

    restored = History.from_dict(json.loads(json.dumps(History([memory]).to_dict())))
    sent = [part.to_dict() for part in history_contents(restored, {})[0].parts]
    assert [part.get("thought_signature") for part in sent] == [None, signature, None]
