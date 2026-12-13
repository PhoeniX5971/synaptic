"""The OpenTelemetry store turns journal entries into a span tree."""

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from synaptic import Agent, Journal, Price, Prices, ToolCall
from synaptic.journal import Buffered
from synaptic.journal.otel import OpenTelemetryStore
from tests.test_cost_budget_fallback import metered
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import scripted


def traced(**options):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    store = OpenTelemetryStore(provider.get_tracer("test"))
    return Journal(store, **options), exporter


def test_a_run_becomes_nested_spans_with_usage_and_cost():
    prices = Prices({"priced": Price(input=2.0, output=10.0)})
    journal, exporter = traced(prices=prices)
    tool = make_tool("lookup", lambda: "ok")
    agent = Agent(metered([tool], [ToolCall("lookup", {}, id="c1")], "done"), tools=[tool], journal=journal)
    agent.run("go")
    spans = {span.name: span for span in exporter.get_finished_spans()}
    names = [span.name for span in exporter.get_finished_spans()]
    assert names == ["model.call", "tool.call", "model.call", "agent.run"]
    run = spans["agent.run"]
    for child in exporter.get_finished_spans()[:3]:
        assert child.parent.span_id == run.context.span_id and child.context.trace_id == run.context.trace_id
    model = exporter.get_finished_spans()[0]
    assert model.attributes["gen_ai.request.model"] == "priced"
    assert model.attributes["gen_ai.usage.input_tokens"] == 1000
    assert model.attributes["gen_ai.usage.output_tokens"] == 100
    assert model.attributes["synaptic.usage.cached_tokens"] == 400
    assert model.attributes["synaptic.cost"] > 0 and model.end_time >= model.start_time
    assert spans["tool.call"].attributes["gen_ai.tool.name"] == "lookup"
    assert run.attributes["synaptic.session_id"] == agent.session.id
    assert [event.name for event in run.events] == ["input"]
    assert journal.entries() == []  # write-only store


def test_failures_set_error_status_and_delegate_runs_nest_under_their_tool_call():
    def boom():
        raise LookupError("boom")

    journal, exporter = traced()
    tool = make_tool("boom", boom)
    failing = Agent(scripted([tool], [ToolCall("boom", {}, id="b")]), tools=[tool], journal=journal)
    with pytest.raises(LookupError):
        failing.run("go")
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["tool.call"].status.status_code == StatusCode.ERROR
    assert by_name["agent.run"].status.status_code == StatusCode.ERROR
    exporter.clear()

    worker = Agent(scripted([], "researched"))
    delegate = worker.as_tool("research", "Research", sync=True)
    lead = Agent(scripted([delegate], [ToolCall("research", {"task": "t"}, id="d1")], "final"), tools=[delegate])
    with journal.scope():
        lead.run("go")
    spans = exporter.get_finished_spans()
    runs = [span for span in spans if span.name == "agent.run"]
    tool_span = next(span for span in spans if span.name == "tool.call")
    inner = next(span for span in runs if span.attributes["synaptic.session_id"] == worker.session.id)
    assert inner.parent.span_id == tool_span.context.span_id and len(runs) == 2
    assert all(span.status.status_code != StatusCode.ERROR for span in spans)


def test_works_behind_a_buffer_and_closes_open_spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    store = Buffered(OpenTelemetryStore(provider.get_tracer("test")))
    journal = Journal(store)
    journal.record("model_request", model_call_id="m1", provider="p", model="x")
    journal.record("tool_call", call_id="t1", name="lookup")
    assert store.flush(timeout=5) and exporter.get_finished_spans() == ()
    journal.close()
    assert sorted(span.name for span in exporter.get_finished_spans()) == ["model.call", "tool.call"]
