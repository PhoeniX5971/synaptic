"""Together streams through the SDK's native async client over fixture HTTP.

These use the installed together SDK's real request building and SSE parsing; they are
not a live-service qualification.
"""

import asyncio
import json
import threading

import httpx
import pytest
from together import AsyncTogether, Together

from synaptic import History, ResponseFormat, ToolRegistry
from synaptic.providers.together import TogetherAdapter

COMMON = {"id": "response-id", "created": 0, "model": "fixture", "object": "chat.completion.chunk"}
CALL = {"id": "native-call", "type": "function", "function": {"name": "echo", "arguments": '{"x":1}'}}


def sse(chunks):
    events = "".join("data: " + json.dumps({**COMMON, **chunk}) + "\n\n" for chunk in chunks)
    return events + "data: [DONE]\n\n"


def stream_reply():
    return sse(
        [
            {"choices": [{"index": 0, "delta": {"content": "ans"}}]},
            {"choices": [{"index": 0, "delta": {"content": "wer", "tool_calls": [dict(CALL, index=0)]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}},
        ]
    )


def adapter(handler, closed=None):
    """A Together adapter whose real SDK clients send requests to `handler`."""
    instance = TogetherAdapter(
        model="fixture",
        history=History(),
        api_key="fixture",
        response_format=ResponseFormat.NONE,
        response_schema=None,
        tools=[],
        tool_registry=ToolRegistry(),
        max_tokens=77,
    )
    transport = httpx.MockTransport(handler)
    instance.client = Together(api_key="fixture", http_client=httpx.Client(transport=transport))
    async_http = httpx.AsyncClient(transport=transport)
    if closed is not None:
        original = async_http.aclose

        async def track():
            closed.append(True)
            await original()

        async_http.aclose = track
    instance.async_client = AsyncTogether(api_key="fixture", http_client=async_http)
    return instance


def test_stream_is_native_async_with_ids_usage_and_per_call_options():
    captured = []

    def handle(request):
        body = json.loads(request.content)
        captured.append(body)
        assert body["stream"] is True
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_reply())

    async def run():
        instance = adapter(handle)
        assert not hasattr(instance, "_scheduler")
        # The SDK looks up platform details once, in the loop's default executor, on its
        # first request (the OpenAI SDK does the same); streaming itself starts no thread.
        [chunk async for chunk in instance.astream("prompt")]
        threads = threading.active_count()
        chunks = [chunk async for chunk in instance.astream("prompt", max_tokens=33)]
        assert threading.active_count() == threads
        final = chunks[-1]
        assert final.is_final and final.text == "answer" and final.finish_reason == "tool_calls"
        assert (final.input_tokens, final.output_tokens) == (12, 3)
        assert next(c.function_call for c in chunks if c.function_call).id == "native-call"
        assert [c.text for c in chunks if c.text and not c.is_final] == ["ans", "wer"]
        assert captured[0]["max_tokens"] == 77 and captured[1]["max_tokens"] == 33
        await instance.aclose()

    assert TogetherAdapter.capabilities.async_transport == "native"
    asyncio.run(run())


def test_sync_invoke_still_uses_the_sync_client():
    def handle(request):
        body = json.loads(request.content)
        assert "stream" not in body
        return httpx.Response(
            200,
            json={
                "id": "response-id", "object": "chat.completion", "created": 0, "model": "fixture",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "answer"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    response = adapter(handle).invoke("prompt")
    assert response.message == "answer" and (response.input_tokens, response.output_tokens) == (12, 3)


@pytest.mark.parametrize("stop", ["close", "abort"])
def test_stopping_early_closes_the_http_stream(stop):
    released = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for line in stream_reply().split("\n\n"):
                yield (line + "\n\n").encode()
                await asyncio.sleep(0)

        async def aclose(self):
            released.append(True)

    def handle(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body())

    async def run():
        instance, abort = adapter(handle), asyncio.Event()
        source = instance.astream("prompt", abort=abort)
        assert (await anext(source)).text == "ans"
        if stop == "close":
            await source.aclose()
        else:
            abort.set()
            with pytest.raises(asyncio.CancelledError):
                await anext(source)
        assert released == [True]
        await instance.aclose()

    asyncio.run(run())


def test_aclose_releases_the_async_client():
    closed = []

    async def run():
        instance = adapter(lambda request: httpx.Response(500), closed)
        await instance.aclose()
        await instance.aclose()

    asyncio.run(run())
    assert closed == [True]


def test_streams_request_usage_and_respect_caller_extra_body():
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        if not bodies[-1].get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": "r", "object": "chat.completion", "created": 0, "model": "fixture",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "x"}}],
                },
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_reply())

    async def run():
        instance = adapter(handle)
        [c async for c in instance.astream("prompt")]
        caller = {"seed_tag": "a", "stream_options": {"include_usage": False}}
        final = [c async for c in instance.astream("prompt", extra_body=caller)][-1]
        partial = {"stream_options": {"continuous_usage_stats": True}}
        [c async for c in instance.astream("prompt", extra_body=partial)]
        instance.invoke("prompt")
        await instance.aclose()
        return caller, partial, final

    caller, partial, final = asyncio.run(run())
    assert bodies[0]["stream_options"] == {"include_usage": True}
    assert bodies[1]["seed_tag"] == "a" and bodies[1]["stream_options"] == {"include_usage": False}
    assert bodies[2]["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}
    assert "stream_options" not in bodies[3]
    assert caller == {"seed_tag": "a", "stream_options": {"include_usage": False}}
    assert partial == {"stream_options": {"continuous_usage_stats": True}}
    assert (final.input_tokens, final.output_tokens) == (12, 3)


def test_a_replacement_client_is_closed_even_if_it_reuses_a_freed_id():
    """Closed clients are tracked by identity, not by id(), which Python reuses."""

    class Client:
        def __init__(self):
            self.closed = 0

        async def close(self):
            self.closed += 1

    async def run():
        instance = adapter(lambda request: httpx.Response(500))
        await instance.aclose()
        for _ in range(50):  # with id()-tracking, a reused address skipped the close
            instance.async_client = Client()
            await instance.aclose()
            assert instance.async_client.closed == 1
            instance.async_client = None

    asyncio.run(run())
