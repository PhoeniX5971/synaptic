"""Token counts, reasoning included, reach the saved reply the same way for every provider.

The streams below are fixtures shaped like real provider responses (a DeepSeek-style reply
whose 20 output tokens are all reasoning), sent through each installed SDK over
httpx.MockTransport. They are not recordings of a live service.
"""

import asyncio
import json
from types import SimpleNamespace as NS

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from together import AsyncTogether, Together

from synaptic import Agent, History, Model, Provider, ResponseChunk
from synaptic.providers import _usage
from synaptic.signal import SignalMode

USAGE = {
    "prompt_tokens": 12,
    "completion_tokens": 20,
    "total_tokens": 32,
    "completion_tokens_details": {"reasoning_tokens": 20},
}
COMMON = {"id": "r", "created": 0, "model": "fixture", "object": "chat.completion.chunk"}


def recorded_stream():
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
        {"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": USAGE},
    ]
    return "".join("data: " + json.dumps({**COMMON, **c}) + "\n\n" for c in chunks) + "data: [DONE]\n\n"


def handler(bodies):
    def handle(request):
        bodies.append(json.loads(request.content))
        if bodies[-1].get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=recorded_stream())
        message = {"role": "assistant", "content": "Hello"}
        reply = {"id": "r", "object": "chat.completion", "created": 0, "model": "fixture",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": message}], "usage": USAGE}
        return httpx.Response(200, json=reply)

    return handle


def model(provider, bodies, **options):
    built = Model(provider, "fixture", api_key="fixture", base_url="http://fixture/v1", automem=True, **options)
    transport = httpx.MockTransport(handler(bodies))
    sync_cls, async_cls = (Together, AsyncTogether) if provider == Provider.TOGETHER else (OpenAI, AsyncOpenAI)
    extra = {} if provider == Provider.TOGETHER else {"base_url": "http://fixture/v1"}
    built.llm.client = sync_cls(api_key="fixture", http_client=httpx.Client(transport=transport), **extra)
    built.llm.async_client = async_cls(
        api_key="fixture", http_client=httpx.AsyncClient(transport=transport), **extra
    )
    return built


def counts(memory):
    return memory.input_tokens, memory.output_tokens, memory.reasoning_tokens


CHAT = [Provider.OPENAI, Provider.DEEPSEEK, Provider.UNIVERSAL_OPENAI, Provider.TOGETHER]


@pytest.mark.parametrize("provider", CHAT)
def test_recorded_stream_counts_reach_the_saved_reply(provider):
    bodies = []

    async def run():
        subject = model(provider, bodies)
        chunks = [chunk async for chunk in subject.astream("hi")]
        return subject, chunks

    subject, chunks = asyncio.run(run())
    assert counts(chunks[-1]) == (12, 20, 20)
    saved = subject.history.entries[-1]
    assert saved.message == "Hello" and counts(saved) == (12, 20, 20)
    restored = History.from_dict(json.loads(json.dumps(subject.history.to_dict()))).entries[-1]
    assert counts(restored) == (12, 20, 20)
    assert bodies[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("provider", CHAT)
def test_non_streamed_reply_carries_the_same_counts(provider):
    bodies = []
    reply = model(provider, bodies).invoke("hi")
    assert counts(reply) == (12, 20, 20) and "stream_options" not in bodies[0]


@pytest.mark.parametrize("mode", ["arun", "astream"])
def test_agent_runs_and_signals_keep_reasoning_counts(mode):
    bodies, turns = [], []
    signals = __import__("synaptic").EventBus()
    signals.on("TurnComplete", turns.append)
    agent = Agent(model(Provider.DEEPSEEK, bodies), signals=signals, signal_mode=SignalMode.NONE)

    async def run():
        if mode == "arun":
            return await agent.arun("hi")
        async for _ in agent.astream("hi"):
            pass
        return agent.session.history.entries[-1]

    assert counts(asyncio.run(run())) == (12, 20, 20)
    assert counts(agent.session.history.entries[-1]) == (12, 20, 20)
    assert turns[0].reasoning_tokens == 20


def test_openai_keeps_a_callers_stream_options():
    bodies = []

    async def run():
        subject = model(Provider.OPENAI, bodies)
        [c async for c in subject.astream("hi", stream_options={"include_usage": False})]
        [c async for c in subject.astream("hi", stream_options={"include_obfuscation": False})]

    asyncio.run(run())
    assert bodies[0]["stream_options"] == {"include_usage": False}
    assert bodies[1]["stream_options"] == {"include_obfuscation": False, "include_usage": True}


def test_provider_counting_rules():
    assert _usage.chat({"prompt_tokens": 5, "completion_tokens": 9}) == (5, 9, None)
    assert _usage.chat(NS(prompt_tokens=5, completion_tokens=9, completion_tokens_details=NS(reasoning_tokens=4))) == (5, 9, 4)
    # Gemini counts thinking outside the candidates count: output includes it.
    assert _usage.gemini(NS(prompt_token_count=7, candidates_token_count=10, thoughts_token_count=30)) == (7, 40, 30)
    assert _usage.gemini(NS(prompt_token_count=7, candidates_token_count=10, thoughts_token_count=None)) == (7, 10, None)
    # xAI: add reasoning only when the total shows it was counted separately.
    assert _usage.xai(NS(prompt_tokens=716, completion_tokens=126, reasoning_tokens=167, total_tokens=1009)) == (716, 293, 167)
    assert _usage.xai(NS(prompt_tokens=100, completion_tokens=50, reasoning_tokens=30, total_tokens=150)) == (100, 50, 30)
    assert _usage.xai(NS(prompt_tokens=3, completion_tokens=2)) == (3, 2, None)
    assert _usage.chat(None) == _usage.gemini(None) == _usage.xai(None) == (None, None, None)


def test_history_without_reasoning_counts_is_written_as_before():
    history = History()
    from synaptic import ResponseMem

    history.add(ResponseMem("x", None, input_tokens=1, output_tokens=2))
    history.add(ResponseMem("y", None, input_tokens=1, output_tokens=2, reasoning_tokens=0))
    entries = history.to_dict()["entries"]
    assert "reasoning_tokens" not in entries[0] and entries[1]["reasoning_tokens"] == 0
    assert ResponseChunk("").reasoning_tokens is None
