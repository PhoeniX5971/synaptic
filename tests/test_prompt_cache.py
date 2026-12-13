"""Prompt caching for every provider: requested where needed, reported everywhere.

Real installed SDKs over httpx.MockTransport where the wire format matters; fixture
responses, not live services.
"""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import anthropic
import httpx
import pytest

from synaptic import Agent, History, Journal, Model, Provider, ResponseMem, Tool, ToolCall
from synaptic.journal import MemoryStore
from synaptic.providers import _usage
from tests.test_token_usage import COMMON, handler, model as chat_model

# Anthropic's SDK moved from httpx to httpx2 in a later major; use whichever it imports.
ahttp = getattr(anthropic._base_client, "httpx2", None) or httpx

CLAUDE_USAGE = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 100}


def claude_handler(bodies):
    def handle(request):
        body = json.loads(request.content)
        bodies.append(body)
        if not body.get("stream"):
            message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "fixture",
                       "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn",
                       "usage": CLAUDE_USAGE}
            return ahttp.Response(200, json=message)
        start = {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "fixture", "content": [],
            "stop_reason": None, "usage": {**CLAUDE_USAGE, "output_tokens": 1}}}
        events = [
            start,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return ahttp.Response(200, headers={"content-type": "text/event-stream"}, content=text)

    return handle


def claude(bodies, **options):
    tool = Tool("lookup", {"name": "lookup", "description": "", "parameters": {"type": "object"}},
                lambda: "ok", add_to_registry=False)
    built = Model(Provider.CLAUDE, "fixture", api_key="fixture", instructions="Be brief.",
                  tools=[tool], automem=True, **options)
    transport = ahttp.MockTransport(claude_handler(bodies))
    built.llm.client = anthropic.Anthropic(api_key="fixture", http_client=ahttp.Client(transport=transport))
    built.llm.async_client = anthropic.AsyncAnthropic(
        api_key="fixture", http_client=ahttp.AsyncClient(transport=transport)
    )
    return built


def counts(memory):
    return (memory.input_tokens, memory.output_tokens, memory.cached_tokens, memory.cache_write_tokens)


def test_claude_marks_cache_points_only_when_asked_and_reports_cache_use():
    bodies = []
    plain = claude(bodies)
    plain.invoke("hi")
    assert "cache_control" not in json.dumps(bodies[0]) and bodies[0]["system"] == "Be brief."

    cached = claude(bodies, prompt_cache=True)
    reply = cached.invoke("hi")
    sent = bodies[1]
    mark = {"type": "ephemeral"}
    assert sent["system"] == [{"type": "text", "text": "Be brief.", "cache_control": mark}]
    assert sent["tools"][-1]["cache_control"] == mark
    assert sent["messages"][-1]["content"][-1] == {"type": "text", "text": "hi", "cache_control": mark}
    # Anthropic counts cache reads and writes outside input_tokens; Synaptic adds them back.
    assert counts(reply) == (1010, 5, 900, 100)

    async def stream():
        return [chunk async for chunk in cached.astream("again")]

    final = asyncio.run(stream())[-1]
    assert final.text == "Hello" and counts(final) == (1010, 5, 900, 100)
    assert bodies[2]["messages"][-1]["content"][-1]["cache_control"] == mark
    restored = History.from_dict(json.loads(json.dumps(cached.history.to_dict()))).entries[-1]
    assert counts(restored) == (1010, 5, 900, 100)


def test_claude_marks_the_last_block_of_a_tool_exchange():
    bodies = []
    subject = claude(bodies, prompt_cache=True)
    exchange = ResponseMem("", None, tool_calls=[ToolCall("lookup", {}, id="toolu_1")])
    exchange.tool_results = [{"name": "lookup", "call_id": "toolu_1", "result": "ok"}]
    subject.history.add(exchange)
    subject.invoke(None)
    last = bodies[0]["messages"][-1]["content"][-1]
    assert last["type"] == "tool_result" and last["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.DEEPSEEK, Provider.UNIVERSAL_OPENAI, Provider.TOGETHER])
def test_chat_providers_report_cached_tokens_and_only_openai_sends_a_key(provider):
    bodies, journal = [], Journal(MemoryStore())
    usage = {"prompt_tokens": 1200, "completion_tokens": 20, "total_tokens": 1220,
             "prompt_tokens_details": {"cached_tokens": 1024}}

    def handle(request):
        bodies.append(json.loads(request.content))
        chunks = [{"choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": usage}]
        text = "".join("data: " + json.dumps({**COMMON, **c}) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text)

    async def run():
        subject = chat_model(provider, [], prompt_cache="tenant-42", journal=journal)
        transport = httpx.MockTransport(handle)
        subject.llm.async_client = type(subject.llm.async_client)(
            api_key="fixture", http_client=httpx.AsyncClient(transport=transport),
            **({} if provider == Provider.TOGETHER else {"base_url": "http://fixture/v1"}),
        )
        return [chunk async for chunk in subject.astream("hi")][-1], subject

    final, subject = asyncio.run(run())
    assert (final.input_tokens, final.cached_tokens, final.cache_write_tokens) == (1200, 1024, None)
    assert subject.history.entries[-1].cached_tokens == 1024
    assert bodies[0].get("prompt_cache_key") == ("tenant-42" if provider == Provider.OPENAI else None)
    assert journal.usage()["cached_tokens"] == 1024
    assert journal.entries(kind="model_response")[0]["cached_tokens"] == 1024


def test_xai_uses_the_key_as_its_conversation_id():
    from synaptic.providers.xai import XAIAdapter
    from tests.test_provider_parity import options

    captured = []

    def create(**kwargs):
        captured.append(kwargs)
        return NS(sample=lambda: NS(content="x", tool_calls=[], usage=None, id="r", finish_reason="stop"))

    client = NS(chat=NS(create=create))
    with patch("synaptic.providers.xai.model.SyncClient", return_value=client), \
            patch("synaptic.providers.xai.model.AsyncClient", return_value=client):
        adapter = XAIAdapter(**options())
    adapter.invoke("hi")
    adapter.prompt_cache = "tenant-42"
    adapter.invoke("hi")
    adapter.prompt_cache = True
    adapter.invoke("hi")
    assert ["conversation_id" in c for c in captured] == [False, True, False]
    assert captured[1]["conversation_id"] == "tenant-42"


def test_provider_cache_counting_rules():
    chat = _usage.chat_fields({"prompt_tokens": 50, "completion_tokens": 5,
                               "prompt_tokens_details": {"cached_tokens": 40}})
    assert (chat["input_tokens"], chat["cached_tokens"], chat["cache_write_tokens"]) == (50, 40, None)
    deepseek = _usage.chat_fields({"prompt_tokens": 50, "completion_tokens": 5, "prompt_cache_hit_tokens": 30})
    assert deepseek["cached_tokens"] == 30
    gemini = _usage.gemini_fields(NS(prompt_token_count=80, candidates_token_count=4,
                                     thoughts_token_count=None, cached_content_token_count=64))
    assert (gemini["input_tokens"], gemini["cached_tokens"]) == (80, 64)
    xai = _usage.xai_fields(NS(prompt_tokens=70, completion_tokens=3, cached_prompt_text_tokens=60))
    assert (xai["input_tokens"], xai["cached_tokens"]) == (70, 60)
    claude_plain = _usage.claude_fields(NS(input_tokens=10, output_tokens=5))
    assert (claude_plain["input_tokens"], claude_plain["cached_tokens"]) == (10, None)
    assert _usage.claude_fields(None)["input_tokens"] is None


def test_agent_runs_keep_cache_counts_in_the_ledger_summary():
    from synaptic import Ledger

    bodies, ledger = [], Ledger()
    agent = Agent(claude(bodies, prompt_cache=True), ledger=ledger)
    assert counts(asyncio.run(agent.arun("hi"))) == (1010, 5, 900, 100)
    assert ledger.summary()["cached_tokens"] == 900
    assert ledger.of("model")[0]["cache_write_tokens"] == 100
