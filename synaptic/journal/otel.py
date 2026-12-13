"""Send the journal to OpenTelemetry: runs, model calls and tool calls become spans.

    from synaptic.journal.otel import OpenTelemetryStore
    synaptic.persist(OpenTelemetryStore())          # uses the global tracer provider

Needs `opentelemetry-api` (the `otel` extra) and whatever SDK and exporter your
application already configures. This store only writes; it has nothing to read back.
"""

from datetime import datetime
from typing import Any, Optional

from .stores import Entry

_USAGE = {
    "input_tokens": "gen_ai.usage.input_tokens",
    "output_tokens": "gen_ai.usage.output_tokens",
    "reasoning_tokens": "synaptic.usage.reasoning_tokens",
    "cached_tokens": "synaptic.usage.cached_tokens",
    "cache_write_tokens": "synaptic.usage.cache_write_tokens",
    "cost": "synaptic.cost",
    "latency_ms": "synaptic.latency_ms",
    "first_chunk_ms": "synaptic.first_chunk_ms",
}


def _ns(entry: Entry) -> int:
    return int(datetime.fromisoformat(entry["at"]).timestamp() * 1_000_000_000)


def _scalars(entry: Entry, skip=("v", "id", "seq", "at", "kind")) -> dict[str, Any]:
    """Flat attributes: OpenTelemetry accepts only strings, numbers and booleans."""
    return {
        f"synaptic.{key}": value
        for key, value in entry.items()
        if key not in skip and isinstance(value, (str, int, float, bool))
    }


class OpenTelemetryStore:
    """Span tree: `agent.run` > `model.call` and `tool.call`; a delegate run nests under
    the tool call that started it. Everything else becomes an event on its run span."""

    def __init__(self, tracer: Any = None) -> None:
        try:
            from opentelemetry import trace
        except ImportError as error:
            raise ImportError("Install the OpenTelemetry API: pip install 'synaptic[otel]'") from error
        self._trace = trace
        self._tracer = tracer or trace.get_tracer("synaptic")
        self._runs: dict[str, Any] = {}
        self._models: dict[str, Any] = {}
        self._tools: dict[str, Any] = {}

    def _start(self, name: str, entry: Entry, parent: Any, attributes: dict[str, Any]):
        context = self._trace.set_span_in_context(parent) if parent is not None else None
        return self._tracer.start_span(name, context=context, start_time=_ns(entry), attributes=attributes)

    def _end(self, span: Any, entry: Entry, failed: Optional[str] = None) -> None:
        if span is None:
            return
        for key, value in entry.items():
            if key in _USAGE and isinstance(value, (int, float)):
                span.set_attribute(_USAGE[key], value)
        if failed is not None:
            span.set_status(self._trace.Status(self._trace.StatusCode.ERROR, failed))
        span.end(end_time=_ns(entry))

    def append(self, entry: Entry) -> None:
        kind, session = entry.get("kind"), str(entry.get("session_id") or "")
        run = self._runs.get(session)
        if kind == "run_start":
            parent = self._tools.get(entry.get("call_id") or "")
            self._runs[session] = self._start("agent.run", entry, parent, _scalars(entry))
        elif kind == "run_end":
            outcome = entry.get("outcome")
            bad = None if outcome in ("completed", "paused") else str(entry.get("detail") or outcome)
            self._end(self._runs.pop(session, None), entry, bad)
        elif kind == "model_request":
            attributes = {
                "gen_ai.operation.name": "chat",
                "gen_ai.system": str(entry.get("provider") or ""),
                "gen_ai.request.model": str(entry.get("model") or ""),
                **_scalars(entry, ("v", "id", "seq", "at", "kind", "provider", "model")),
            }
            self._models[entry["model_call_id"]] = self._start("model.call", entry, run, attributes)
        elif kind in ("model_response", "model_error"):
            span = self._models.pop(entry.get("model_call_id") or "", None)
            if span is not None and entry.get("finish_reason"):
                span.set_attribute("gen_ai.response.finish_reasons", [str(entry["finish_reason"])])
            self._end(span, entry, str(entry.get("detail") or entry.get("error")) if kind == "model_error" else None)
        elif kind == "tool_call":
            attributes = {"gen_ai.tool.name": str(entry.get("name") or ""), **_scalars(entry)}
            self._tools[entry["call_id"]] = self._start("tool.call", entry, run, attributes)
        elif kind in ("tool_result", "tool_error") and entry.get("call_id") in self._tools:
            failed = str(entry.get("error")) if kind == "tool_error" else None
            self._end(self._tools.pop(entry["call_id"]), entry, failed)
        elif run is not None:
            run.add_event(str(kind), attributes=_scalars(entry), timestamp=_ns(entry))

    def read(self, **filters: Any) -> list[Entry]:
        return []

    def close(self) -> None:
        for spans in (self._models, self._tools, self._runs):
            for span in spans.values():
                span.end()
            spans.clear()
