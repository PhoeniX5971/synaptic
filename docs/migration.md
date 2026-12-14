# Migration notes

## First hardening tranche

- ResponseMem, ResponseChunk and TurnComplete token counts default to None when
  unavailable. Use `value or 0` only when deliberately aggregating unknown as zero.
  Memories also expose finish_reason and provider extensions.
- Model.bind_tools([tool, tool]) deduplicates. A different explicit definition
  with the same name raises; pass replace=True to update it. unbind_tools(*names)
  removes local bindings. A registry-owned tool is removed with registry.unregister;
  removing a local override can reveal a same-name registry tool. Read Model.tools
  as a snapshot; use binding/registry methods to change provider schemas.
- Retry defaults to ConnectionError/TimeoutError and never restarts after any
  yielded chunk. Model autorun must be False to retry; unknown producers require
  retry_safe=True, asserting they cannot execute effects before returning/yielding.
  No generic restart/reset protocol is offered. `@retry` remains caller-controlled
  and can repeat effects; configure its exception filter and ensure repetition is safe.
- Async execution resolves Future/custom awaitable results. Sync helpers reject
  async results and close returned coroutines; they do not cancel caller-owned
  Futures or claim a rejected awaitable has not already performed work.
- Historical History.MemoryList/memoryList became entries/memory_list before this
  tranche; the recovered tests now reflect that prior migration.

## MCP results and lifecycle

MCP tool wrappers now return a JSON envelope, not a string or bare structured value:

```python
from synaptic.mcp import extract_text, legacy_result

result = await tool.run(text="hello")
print(result["structured_content"])
print(result["content"])  # all typed media/text/resource blocks
print(extract_text(result))
old_shape = legacy_result(result)  # explicitly lossy compatibility path
```

Envelope version 1 also carries has_structured_content, is_error, metadata,
extensions and provenance. `normalize_result(raw_sdk_result)` is available for
MCPSession.call_tool users. Tool failure is `is_error=True`; call-level protocol
errors raise MCPProtocolError with code/data; transport failures raise
MCPTransportError. A transport timeout/cancellation does not prove no tool effect
occurred. These operations never automatically replay a tool call.

Failed sessions require `await session.reconnect()` or close then connect.
`close()` is idempotent. A shutdown timeout leaves state `closing`, preventing
replacement until the old task actually exits. Do not concurrently share one
session across event loops. Periodic ping detects idle transport death; detection
is bounded by health_interval + request_timeout, not instantaneous.

`MCPSession(..., discovery_limits=DiscoveryLimits(...), connect_timeout=...,
shutdown_timeout=..., health_interval=..., request_timeout=...)` configures limits.
Discovery consumes all pages and returns a copy; limit/validation/timeout failures
preserve the previous catalog. MCPHub accepts existing server configs but its
registry refresh/removal semantics are still under review.

Install the MCP extra (`mcp>=1.30,<3`). At the time of this note only 1.30.0 was
measured; MCP SDK 2 support was added later (see "Newer SDK majors" below).

## Completed follow-up contracts

- Install only required provider extras; `pip install -e '.[all]'` installs all.
  Core now requires Pydantic 2 and jsonschema, with Python >=3.11. SDK imports are lazy;
  missing support names the required extra. `.env` loading belongs to the application.
  The existing LICENSE text is included as package metadata without relicensing.
- Models now have isolated registries. Explicit `tools=[...]`, `tool_registry=...`,
  or `legacy_registry=True` replace reliance on implicit global decorators.
  Agent tools must be registered with the Agent. Close disposable subscriptions
  and call `await model.aclose()` when async clients were used.
- Tool definitions/defaults/metadata are snapshots. Replace definitions rather than
  assigning fields. `registry.all()` is read-only. Caller arguments override defaults;
  policy sees validated effective arguments. Pydantic coercion is explicit behavior.
- Use injectable Executors or Model.propose/apropose for externally owned effects.
  Streaming proposals use autorun=False. ToolCall.id is native or generated and stable;
  supply_results requires complete, unique correlation. Partial deltas cannot execute.
- MCP unload uses exact ownership, and aliases containing separators/invalid characters
  or exceeding 64 characters change to bounded hashes. Resolve via hub.resolve_alias.
  load_all now returns per-server exceptions alongside successes. Routing registrations
  are hub-owned. Unload does not revoke captured handles; remove drains and invalidates.
- EventBus defaults to isolated observer errors; choose errors="raise" for fail-fast
  behavior. Observer callbacks receive copies. Agent.session.outcome distinguishes
  cancellation, failure and budget exhaustion; reset retains conversation history.
- Finish reasons use portable categories; inspect extensions.native_finish_reason for
  differing native values. xAI raw audio now fails explicitly. Read provider-matrix.md
  for actual supported modalities and differences in structured output.
- ContentBlock and version-1 history serialization preserve media and call correlation.
  Optional token budgets need an application-supplied counter. Lossy duplicate-result
  compaction stays opt-in. Interrupted streamed memories are marked incomplete.
- Retry includes transient SDK/status classification, retry-after, exponential bounded
  jitter and total deadlines. Sync deadlines cannot preempt a blocking call. Autorun
  and first visible output remain replay barriers; generic @retry remains caller-owned.
- Diagnostics default to metadata. Use DiagnosticBus(payloads=True, secrets=...,
  redact=...) for intentional payload collection. Redaction precedes every sink.
  scope(session_id=..., run_id=...) isolates correlation; QueuedSink bounds delivery,
  exposes dropped/failures counters, and drains on close. JSONLWriter rotates files.

The earlier statement that hub refresh remained under review is historical and is
superseded by these contracts. See [runtime contracts](contracts.md) for lifecycle
semantics and [support](support.md) for exact measured limits.

## Incremental execution follow-up

Model autorun now stops and raises on tool/executor/output-validation failure. Earlier
receipts remain in history when automem is enabled, and in `model.last_response` otherwise.
Agent preserves the same evidence for failures/cancellation, including strict observer
errors. Tool result records now carry call IDs on all Model autorun paths.

Use `response.tool_outcomes` to distinguish succeeded, denied, not_started, started,
uncertain and reconciled calls. History v1 preserves these in extensions. An incomplete
response blocks provider continuation even if all receipts exist; explicitly acknowledge
with complete_tool_call/supply_results, retaining known receipts unchanged. Successful or
uncertain calls cannot be replayed by execution helpers. This does not provide durable
exactly-once execution across process failure.

Pass `abort` on sync, async or streaming Model/Agent calls. Custom delayed executors can
opt into `manages_admission=True` and use Invocation.check_cancelled/begin_effect after
queue admission; existing opaque executors retain conservative uncertain-effect semantics.
See contracts.md before implementing a custom executor.

## Integration review

- Retry + Model + automem now retries invisible effect-free generation failures without
  duplicating prompts. Failed-attempt records live in history.failed_attempts (also with
  automem disabled). Partial output and autorun effects remain replay barriers.
- History.entries is now actively rechecked as bounded provider context after result
  growth and before submission. An oversized exchange can disappear from context while
  remaining in history.recovery. Inspect recovery for receipts and reconcile pending
  entries there; dropping context no longer permits bypassing incomplete execution.
- History v1 adds optional recovery/failed_attempts fields. New readers accept old records;
  older software may discard the new sections and must not round-trip these snapshots.
  Reattach token counters/budget policies after restoration. Retention is consumer-owned.
- Contradictory IDs, mixed tagged/positional inputs and ambiguous partial positional
  records now raise before mutation, including on restoration. Valid complete untagged
  positional lists remain supported. Known receipts cannot be replaced by changing format.
- Wheel/sdist now include py.typed. Model/Agent invocation signatures and Model stream/
  proposal returns remain typed after ownership decoration. Dynamic SDK payloads and
  generic Retry targets still have intentionally limited static typing.

Run scripts/check_quality.py and scripts/check_release.py under the frozen development
Python. The install harness now invokes the development host's mypy against each selected
isolated target, so run it with that host rather than a bare core-only Python interpreter.

## Tool latency and literal non-ASCII JSON

- Provider-bound JSON text no longer escapes non-ASCII characters. Requests are still
  valid JSON; consumers that compared or hashed the escaped text, or use an endpoint
  that needs ASCII, call `synaptic.set_ensure_ascii(True)`.
- Claude/xAI structured-output messages now contain literal non-ASCII characters.
- `tool_end` result copies gain `latency_ms`; handlers that compare the whole dict to a
  receipt must ignore that key. Execution journal entries may gain `latency_ms`.

## Native tool-result content

- Chat Completions tool messages previously contained the whole receipt JSON
  (`name`, `call_id`, `result`); they now contain only the value. Error receipts become
  `{"error": message}`.
- Claude tool results are JSON for structured values instead of a Python repr, and
  error receipts set `is_error`. Gemini/Vertex error receipts use the `error` key
  instead of `{"result": message}`. xAI string results are no longer JSON-quoted.
- `Agent.run` with a `signals` bus now emits `ToolCallResult`; async handlers on that
  bus require `arun()`/`astream()`.
- `result_text` moved to `synaptic.providers._results`; the `openai_.helpers` re-export remains.

## Unified agent loop and tool-error handling

- `Agent.arun` is now the stream drained: `text_delta` handlers and signal collectors
  attached to an agent fire during `arun` as well. Code that patched `Model.ainvoke` to
  intercept agent calls must patch the streaming path instead.
- After a failed `arun`, history holds the partial incomplete response (as `astream`
  always did) rather than only the model's last response.
- New `tool_error` event; the ledger gains a `tool_error` entry between `tool_start` and
  `run_end` for a raising tool.
- Execution journal entries may have status `failed`.
- Two agents can no longer run nested on one `Model`; give each its own instance.
- A history compiler returning an empty list or a non-Memory item now raises.

## Schema enforcement option and diagnostic call IDs

- No default changes: Universal OpenAI and DeepSeek still send `json_object` unless
  `enforce_schema=True`. Adapter subclasses of `OpenAIAdapter` that relied on getting
  `json_object` automatically now inherit `enforce_schema = True` and should set it False.
- Diagnostic events gain `model_call_id`; `model.stream.end` gains `prompt` and `role`.

## Extensions and returned preparation errors

- New and opt-in: `Agent(extensions=...)`, `FinalAnswer`, `Extension`, `agent.add_tools`,
  `remove_tools`, `instructions`, `finish`, `notify`. `Session.to_dict()` gains an
  `extensions` key only when an extension stored state.
- Behaviour change for `tool_errors="return"` (introduced one release ago): a call to an
  unknown tool, or with arguments that fail validation, is now returned to the model
  instead of raising. The default `"raise"` mode is unchanged.

## Retry classification

`transient()` now treats HTTP transport errors (broken or timed-out connections and
streams) as temporary, so existing `Retry`/`retry` users will see those retried before
first output. Agents do not retry unless given `retry=`.

## Together streams natively

- `Provider.TOGETHER` streaming now uses the SDK's `AsyncTogether` client instead of a
  worker thread draining the synchronous iterator. `invoke` is unchanged.
- `TogetherAdapter.capabilities.async_transport` is now `"native"` (was `"bounded-thread"`).
- Close Together models with `await model.aclose()` (or `close()` for the sync client) as
  for other providers; the async client holds its own connection pool.

## Consistent token counts

- New `reasoning_tokens` on responses, final stream chunks, `TurnComplete`, ledger
  entries and diagnostics.
- **Gemini and xAI `output_tokens` now include reasoning tokens** when the provider
  reports them separately (Gemini thinking models; xAI reasoning models), matching the
  OpenAI-style meaning. Totals for those models will be higher than before, and closer
  to what is billed. Other providers' numbers are unchanged.
- Together streams now request usage by default, so streamed Together replies carry
  token counts without an `extra_body`.
- OpenAI-family adapters no longer overwrite a caller's `stream_options`.
- Saved histories may contain `reasoning_tokens`; load them with this version or later.

## Agent-layer corrections

- `model.instructions` and the model's bound tools no longer keep extension content
  after a run. Code that read the composed prompt from `model.instructions` afterwards
  should observe it during the run instead.
- After a failed async run with no output, history no longer ends with an empty
  incomplete response; there is nothing to reconcile in that case.
- An agent with two tools of the same name (registry and extensions combined) now fails
  at construction instead of silently preferring one.
- `Session.extensions["final"]` is cleared at the start of each run.
- A subagent that exhausts its turns raises `RuntimeError` in the lead, not
  `BudgetExceeded`.

## MCP hub corrections

- Startup failures are `MCPTransportError` (a `ConnectionError`) with a readable cause
  instead of a raw exception group; code matching the raw SDK exception types at
  startup should match `MCPTransportError`. `ImportError` for a missing SDK is unchanged.
- A tool call that exceeds `request_timeout` now raises `MCPTimeoutError` (still a
  `TimeoutError`) and no longer closes the connection or fails sibling calls.
- A full hub raises `MCPTimeoutError` with `dispatched=False` instead of a bare
  `TimeoutError`.
- New `MCPHub(request_timeout=, connect_timeout=)`; new exports `MCPTimeoutError`.
- `repr(HttpMCPServer)` / `repr(StdioMCPServer)` no longer show headers or env.
- A second run on a finished session no longer raises `Session is 'done'`; code that
  relied on that error to prevent reuse must check `session.state` itself.

## Newer SDK majors

- Extras now allow the next major of each SDK: openai 3, anthropic 2, google-genai 2,
  google-cloud-aiplatform 2, together 3 and mcp 2. The lock file pins those; the
  previous majors still pass the test and typing gate.
- MCP SDK 2 needed client changes (renamed error class, moved constants, snake_case
  fields, pagination parameters, httpx2 transport); Synaptic handles both SDK majors
  with the same public behaviour, except that SDK 2 drops unknown vendor fields from
  tool results.

## Journal

- New and opt-in: `synaptic.persist`, `Journal`, `JournalError`, `synaptic.journal`
  stores, `Agent(journal=)`, `Model(journal=)`. Nothing is recorded unless enabled.
- Ledger entries gain detail: `run_end` carries `error`/`detail` when a run did not
  complete, `retry` carries `pause`, and a `final` entry records a run ended by a tool.

## Prompt caching and the Anthropic SDK 2 fix

- New `Model(prompt_cache=)`, `cached_tokens` and `cache_write_tokens`.
- Anthropic `input_tokens` now includes cached tokens. It only differs from before when
  caching is in use.
- **Fix:** with Anthropic SDK 2 the Claude adapter failed on every call
  (`unexpected keyword argument 'temperature'`), because that SDK removed the sampling
  parameters. `temperature` is no longer sent on SDK 2; on earlier SDKs it still is.

## Cost, budgets and fallback

- New and opt-in: `Price`, `Prices`, `Budget`, `Agent(budget=, fallbacks=)`,
  `Journal(prices=)`, `agent.spent`. `BudgetExceeded` is exported from `synaptic`.
- Ledger and journal `run_end` entries gain `spent`; journal `model_response` entries
  gain `model` and `cost`.

## Pause and resume

- New and opt-in: `Pause`, `agent.resume` / `aresume` / `astream_resume`,
  `ResponseMem.paused`, session state and outcome `paused`.

## Reasoning text

- New `reasoning` on responses and chunks and a `reasoning_delta` agent event.
- Gemini: text from thought parts moved from `message` to `reasoning`.
- Vertex: text from thought parts moved from `message` to `reasoning`.
- No action needed: replies from Claude, Gemini and Vertex may carry new `extensions`
  entries (`claude_blocks`, `gemini_thought_signatures`, `vertex_thought_signatures`).
  Keep them when storing history yourself; tool use with reasoning depends on them.

## Steering

- New: `agent.steer(...)`, `NotRunning`, the `steer_applied` event, the `steer` ledger
  and journal kind, and `Session.pending` with an optional `pending` key in saved
  sessions. Nothing changes for code that does not steer.
- The loop generator can yield an `("emit", event, *args)` step; custom drivers of
  `synaptic.agent._loop.turns` (private) must deliver it.

## Approvals

- New and optional: `Approval`, the `approval_requested` / `approval_resolved` events
  and the `approval` journal kind. Bool callbacks are unchanged.
- A permission callback that accepts `**kwargs` or a `call_id` parameter now receives
  `call_id`.

## Tool progress

- New: `synaptic.progress`, `ProgressSink`, the `tool_progress` event; MCP progress
  notifications are forwarded. `Agent.notify` is unchanged (delivered after the batch).

## MCP hub

- New: `MCPHub.add_server(server)`. A tool published for a server that was later
  removed now raises `RuntimeError` when called, also if the name was added again.

## Compaction

- New and opt-in: `Compaction`, `Compactor`, `CompactionPolicy`, `CompactionRecord`,
  `SummaryFormat` (also under `synaptic.compaction`), the `compaction_*` events and the
  `compaction` ledger/journal kind.
- New extension hooks `before_turn` / `abefore_turn`; existing extensions are unaffected.
- Responses kept across a compaction carry `extensions["usage_stale"]`.

## Todos and hub follow-ups

- New: `Todos(model_items="optional" | "skippable" | "required")`; the default keeps
  model-added items optional as before.
- Fixed: a server added to a hub under a name that was removed no longer inherits the
  removed server's reconnect backoff.
