"""Reasoning (thinking) text is surfaced the same way by every adapter that reports it."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import httpx
import pytest

from synaptic import Agent, History, Journal, Provider
from synaptic.journal import MemoryStore
from synaptic.providers._chat_history import history_messages
from tests.test_prompt_cache import ahttp, claude
from tests.test_token_usage import COMMON, model as chat_model


def chat_handler(field):
    def handle(request):
        body = json.loads(request.content)
        if not body.get("stream"):
            message = {"role": "assistant", "content": "42", field: "Let me think. Six times seven."}
            return httpx.Response(200, json={"id": "r", "object": "chat.completion", "created": 0, "model": "m",
                                             "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", field: "Let me think. "}}]},
            {"choices": [{"index": 0, "delta": {field: "Six times seven."}}]},
            {"choices": [{"index": 0, "delta": {"content": "42"}, "finish_reason": "stop"}]},
        ]
        text = "".join("data: " + json.dumps({**COMMON, **c}) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text)

    return handle


def rewired(provider, field, **options):
    subject = chat_model(provider, [], **options)
    transport = httpx.MockTransport(chat_handler(field))
    extra = {} if provider == Provider.TOGETHER else {"base_url": "http://fixture/v1"}
    subject.llm.client = type(subject.llm.client)(
        api_key="fixture", http_client=httpx.Client(transport=transport), **extra)
    subject.llm.async_client = type(subject.llm.async_client)(
        api_key="fixture", http_client=httpx.AsyncClient(transport=transport), **extra)
    return subject


@pytest.mark.parametrize("provider, field", [
    (Provider.DEEPSEEK, "reasoning_content"), (Provider.UNIVERSAL_OPENAI, "reasoning_content"),
    (Provider.OPENAI, "reasoning"), (Provider.TOGETHER, "reasoning"),
])
def test_chat_providers_surface_reasoning_in_streams_and_replies(provider, field):
    journal = Journal(MemoryStore())
    subject = rewired(provider, field, journal=journal)

    async def run():
        return [chunk async for chunk in subject.astream("6*7?")]

    chunks = asyncio.run(run())
    assert [c.reasoning for c in chunks if c.reasoning and not c.is_final] == ["Let me think. ", "Six times seven."]
    assert [c.text for c in chunks if c.text and not c.is_final] == ["42"]
    assert chunks[-1].reasoning == "Let me think. Six times seven." and chunks[-1].text == "42"
    saved = subject.history.entries[-1]
    assert (saved.message, saved.reasoning) == ("42", "Let me think. Six times seven.")
    restored = History.from_dict(json.loads(json.dumps(subject.history.to_dict()))).entries[-1]
    assert restored.reasoning == saved.reasoning
    assert journal.entries(kind="model_response")[0]["reasoning"] == saved.reasoning
    assert subject.invoke("again").reasoning == "Let me think. Six times seven."
    # Reasoning is never sent back to the provider as context.
    assert "Let me think" not in json.dumps(history_messages(subject.history, "", {}))


def thinking_handler(bodies):
    def handle(request):
        body = json.loads(request.content)
        bodies.append(body)
        usage = {"input_tokens": 10, "output_tokens": 5}
        if not body.get("stream"):
            content = [{"type": "thinking", "thinking": "Weigh both options.", "signature": "sig"},
                       {"type": "text", "text": "Option A."}]
            return ahttp.Response(200, json={"id": "msg", "type": "message", "role": "assistant", "model": "m",
                                             "content": content, "stop_reason": "end_turn", "usage": usage})
        events = [
            {"type": "message_start", "message": {"id": "msg", "type": "message", "role": "assistant",
                                                  "model": "m", "content": [], "stop_reason": None, "usage": usage}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Weigh both "}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "options."}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Option A."}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return ahttp.Response(200, headers={"content-type": "text/event-stream"}, content=text)

    return handle


def test_claude_thinking_blocks_become_reasoning_and_agents_emit_it():
    import anthropic

    subject = claude([])
    transport = ahttp.MockTransport(thinking_handler([]))
    subject.llm.client = anthropic.Anthropic(api_key="fixture", http_client=ahttp.Client(transport=transport))
    subject.llm.async_client = anthropic.AsyncAnthropic(
        api_key="fixture", http_client=ahttp.AsyncClient(transport=transport))
    reply = subject.invoke("which?")
    assert (reply.message, reply.reasoning) == ("Option A.", "Weigh both options.")

    thoughts, words = [], []
    agent = Agent(subject)
    agent.on("reasoning_delta", thoughts.append)
    agent.on("text_delta", words.append)
    final = asyncio.run(agent.arun("and now?"))
    assert thoughts == ["Weigh both ", "options."] and words == ["Option A."]
    assert (final.message, final.reasoning) == ("Option A.", "Weigh both options.")


def test_gemini_thought_parts_are_reasoning_not_answer_text():
    from google.genai import types
    from synaptic.providers.gemini import GeminiAdapter
    from tests.test_provider_parity import options

    parts = [types.Part(text="Consider the units.", thought=True), types.Part(text="It is 12 km.")]
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason="STOP", content=types.Content(parts=parts))])

    async def stream(**kwargs):
        async def source():
            yield response

        return source()

    client = NS(models=NS(generate_content=lambda **kwargs: response),
                aio=NS(models=NS(generate_content_stream=stream)))
    with patch("synaptic.providers.gemini.model.genai.Client", return_value=client):
        adapter = GeminiAdapter(**options())
    reply = adapter.invoke("how far?")
    assert (reply.message, reply.reasoning) == ("It is 12 km.", "Consider the units.")

    async def run():
        return [chunk async for chunk in adapter.astream("how far?")]

    chunks = asyncio.run(run())
    assert chunks[-1].text == "It is 12 km." and chunks[-1].reasoning == "Consider the units."
    assert [c.reasoning for c in chunks if not c.is_final and c.reasoning] == ["Consider the units."]
