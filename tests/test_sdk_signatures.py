"""Every argument an adapter sends must be one the installed SDK method accepts.

Adapter tests that fake the SDK client cannot notice an SDK removing a parameter
(Anthropic SDK 2 dropped `temperature`). These checks compare real request arguments
with the real method signatures, with no network involved.
"""

import asyncio
import inspect

import pytest

from synaptic import Model, Provider, ResponseFormat, Tool

TOOL = Tool(
    "lookup",
    {"name": "lookup", "description": "", "parameters": {"type": "object", "properties": {}}},
    lambda: 1,
    add_to_registry=False,
)
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def unknown(sent, method):
    parameters = inspect.signature(method).parameters
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return []
    return sorted(set(sent) - set(parameters))


def build(provider, **options):
    return Model(provider, "fixture", api_key="fixture", base_url="http://fixture/v1", **options)


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.DEEPSEEK, Provider.UNIVERSAL_OPENAI])
@pytest.mark.parametrize("structured", [False, True])
def test_chat_completions_arguments(provider, structured):
    options = (
        {"response_format": ResponseFormat.JSON, "response_schema": SCHEMA, "enforce_schema": True}
        if structured
        else {"tools": [TOOL], "prompt_cache": "key"}
    )
    adapter = build(provider, **options).llm
    for streaming in (False, True):
        sent = adapter._request([], streaming, {})
        assert unknown(sent, adapter.client.chat.completions.create) == []
        assert unknown(sent, adapter.async_client.chat.completions.create) == []


def test_together_arguments():
    adapter = Model(Provider.TOGETHER, "fixture", api_key="fixture", tools=[TOOL]).llm
    for streaming in (False, True):
        sent = adapter._request("hi", "user", None, None, streaming, {})
        assert unknown(sent, adapter.client.chat.completions.create) == []
        assert unknown(sent, adapter.async_client.chat.completions.create) == []


@pytest.mark.parametrize("structured", [False, True])
def test_claude_arguments(structured):
    options = (
        {"response_format": ResponseFormat.JSON, "response_schema": SCHEMA}
        if structured
        else {"tools": [TOOL], "prompt_cache": True}
    )
    adapter = Model(Provider.CLAUDE, "fixture", api_key="fixture", instructions="Be brief.", **options).llm
    sent = adapter._build_request("hi", "user")
    assert unknown(sent, adapter.client.messages.create) == []
    assert unknown(sent, adapter.async_client.messages.stream) == []


def test_xai_arguments():
    from xai_sdk.sync.client import Client

    captured = {}

    class Recorder:
        class chat:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

    async def run():  # the xAI SDK creates its async channel on a running loop
        model = Model(Provider.XAI, "fixture", api_key="fixture", tools=[TOOL], prompt_cache="key")
        model.llm._create_chat(Recorder, "hi", None)
        missing = unknown(captured, Client(api_key="fixture").chat.create)
        await model.aclose()
        return missing

    assert asyncio.run(run()) == [] and captured["conversation_id"] == "key"


def test_gemini_and_vertex_call_shapes():
    from google.genai import models
    from vertexai.generative_models import GenerativeModel

    for method in (models.Models.generate_content, models.AsyncModels.generate_content_stream):
        assert {"model", "contents", "config"} <= set(inspect.signature(method).parameters)
    for method in (GenerativeModel.generate_content, GenerativeModel.generate_content_async):
        assert {"contents", "generation_config", "tools"} <= set(inspect.signature(method).parameters)
