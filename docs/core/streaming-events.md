# Streaming And Events

Synaptic streaming uses async iterators that yield `ResponseChunk`.

## ResponseChunk

```python
ResponseChunk(
    text="",
    is_final=False,
    function_call=None,
    finish_reason=None,
    input_tokens=0,
    output_tokens=0,
    reasoning_tokens=None,
    reasoning="",
)
```

- `text`: text delta or accumulated final text.
- `is_final`: true on the final chunk.
- `function_call`: optional `ToolCall`.
- `finish_reason`: provider finish reason when available.
- `input_tokens` / `output_tokens` / `reasoning_tokens`: token counts when available,
  on the final chunk. See [token counts](model.md#token-counts) for what they mean.

## Model Streaming

```python
async for chunk in model.astream("Write a status update"):
    if not chunk.is_final:          # the final chunk repeats the whole text
        print(chunk.text, end="")
```

## Abort Streaming

```python
import asyncio

abort = asyncio.Event()

async for chunk in model.astream("Long task", abort=abort):
    if should_stop():
        abort.set()
```

Every adapter streams through its SDK's native async API and stops cooperatively
when the abort event is set; closing the stream early also closes the provider
connection.

## EventBus

```python
from synaptic import EventBus

events = EventBus()
events.on("text_delta", lambda text: print(text, end=""))
events.on("tool_start", lambda call: print("tool", call.name))
```

Async handlers are supported by `aemit`, which `Agent.arun` uses.

## Agent Events

- `text_delta`: streamed text from `Agent.astream` and `Agent.arun`.
- `reasoning_delta`: streamed reasoning (thinking) text, when the provider returns it.
- `tool_start`: before a tool runs.
- `approval_requested`: a permission callback is about to be asked about a call.
- `approval_resolved`: it answered; receives the call and the `Approval`.
- `tool_progress`: a running tool reported progress; receives the call and a report with
  `call_id`, `name`, `fraction`, `message`, `partial`.
- `tool_end`: after a tool result or error. The observer's `result` copy carries
  `latency_ms`: executor time only, excluding policy and observer time (0 when denied).
- `compaction_start`, `compaction_end`, `compaction_failed`: see the
  [compaction guide](compaction.md).
- `steer_applied`: input given with `agent.steer` was added to the conversation; receives
  the number of messages.
- `paused`: the run stopped to wait for a person; receives the pending call's details.
- `fallback`: the run moved to a fallback model (`source, target`).
- `tool_error`: a tool raised and the run is ending; same arguments as `tool_end`, with
  `error` and `latency_ms`. Not fired when the failure is returned to the model.
- `step_end`: after each model response in an agent loop; `response.latency_ms` is the
  model-call duration.

## Tool Latency

```python
agent.on("tool_end", lambda call, result: print(call.name, result["latency_ms"], "ms"))
```

The same value is journaled per call ID in `response.tool_outcomes[call_id]["latency_ms"]`
(also for `Model(autorun=True)`), on the `ToolCallResult` signal and in the `agent.tool`
log event. It is never added to `tool_results`, so it is not sent to the provider.

## Diagnostic log events

`enable_logging(path)` (or a `DiagnosticBus`) records model calls as `model.invoke`,
`model.ainvoke`, or `model.stream.start` / `model.stream.chunk` / `model.stream.end`.
Every event of one model call carries the same `model_call_id`, so concurrent calls can
be told apart. `model.stream.end` is self-contained: it has `prompt` and `role` as well
as `response`, token counts and `latency_ms`. `prompt`, `context` and `response` appear
only when payload logging is enabled.
