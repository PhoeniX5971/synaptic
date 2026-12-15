# Changelog

## Unreleased — integration qualification

- Shared run context for `Flow` and `Pipeline`: `run`/`arun`/`astream(..., context=...)` gives every stage one dict or object to read and change. A step or `next` function with a second parameter receives it; `Flow.add(..., prompt=, save=)` and `Stage(step, prompt=, save=)` build an agent's input from it and store its output in it. Kept across pause and resume; recorded on `stage_end` journal entries.
- Agents as `Pipeline` steps and `Flow` nodes: `astream` yields every stage's chunks tagged with the stage, `stage_start` / `stage_end` events, one journal run for all stages, abort, and a paused stage pauses and resumes the pipeline. `Flow.add(name, agent, next=...)`; `start=` begins at a named stage.
- Fixed: compacting an empty history raised `IndexError`.
- Docs: streaming examples skip the final chunk (it repeats the whole text); the Flow and Pipeline examples now run as written.
- Repository tidy-up: new README, four provider examples in `examples/live/` that the test suite runs against a scripted model, old scratch scripts and an unused screenshot removed, package metadata added.
- Fixed: a buffered journal store that was failing retried on every new entry instead of waiting `retry_after`.
- `Todos(model_items=...)` can make items the model adds itself binding.
- Fixed: a server re-added to an MCP hub under a removed name started inside the old server's reconnect backoff.
- Compaction: `Compaction(summarizer, policy)` keeps a long conversation inside the context window by replacing older history with one structured summary; token-sized kept tail, safe cuts, folding, chunking, truncation fallback, events and records. Also usable without an agent through `Compactor`.
- Extensions can act at each turn boundary with `before_turn` / `abefore_turn`.
- `MCPHub.add_server` registers a server on a hub that is already in use.
- Live tool progress: `progress(fraction, message, partial)` from inside any tool emits `tool_progress` at once; MCP progress notifications are forwarded.
- Structured approvals: a permission callback can return `Approval` to give the model a denial reason or run the call with edited arguments; `approval_requested` / `approval_resolved` events.
- Steering: `agent.steer(message)` gives a running agent more input at its next turn boundary, from another task or thread; unreached input is saved with the session.
- Tool use with provider reasoning now continues past the first turn: Claude thinking blocks and Gemini/Vertex thought signatures are kept and returned as the providers require.
- Fixed: the Vertex adapter raised when a reply contained a function call; Vertex thought parts are now `reasoning`.
- Skills can be unloaded with `Skills(..., allow_unload=True)`.
- MCP resources and prompts through the hub (`list_resources`, `read_resource`, `list_prompts`, `get_prompt`) and as agent tools (`hub.resource_tools()`); new MCP guide.
- `synaptic.journal.otel.OpenTelemetryStore`: export runs, model calls and tool calls as OpenTelemetry spans (`otel` extra).
- Reasoning (thinking) text surfaced uniformly: `response.reasoning`, `chunk.reasoning` and a `reasoning_delta` event.
- Pause for a person and resume later: raise `Pause` from a tool or permission check, then `agent.resume(value, approve=)`, in the same process or after restoring the session.
- Cost accounting (`Price`, `Prices`, `Journal(prices=)`), run budgets (`Budget`, `agent.spent`) and automatic fallback models (`Agent(fallbacks=)`).
- Prompt caching for every provider: `Model(prompt_cache=)` requests it where needed (Claude cache points, OpenAI cache key, xAI conversation ID) and `cached_tokens` / `cache_write_tokens` are reported everywhere.
- Fixed: the Claude adapter failed on every call with Anthropic SDK 2, which removed `temperature`.
- Journal: `Buffered` background writing (also for stores with async methods), `on_error` and `retry_after` so a failing store never stalls a run.
- Opt-in persistence: `synaptic.persist(path_or_store)` journals every model request, response, error, retry, tool call and result, token counts and timings for any provider, with JSON-lines and SQLite stores, redaction, strict mode and session resume.
- CI passes on Linux (CPython 3.11 to 3.14), macOS and Windows.
- Supports the next major of every SDK (openai 3, anthropic 2, google-genai 2, google-cloud-aiplatform 2, together 3, mcp 2) alongside the previous one; MCP client ported to work on SDK 1 and 2.
- A finished session accepts a follow-up run without `reset()`.
- Verified on CPython 3.14; CI adds 3.14 and non-gating macOS and Windows jobs; calls deprecated in 3.14 replaced.
- MCP hub fixes from a production-readiness review: failed servers can be reloaded, backoff covers failed reconnects, a slow tool call no longer tears down the shared connection, concurrent callers share one reconnect, the tool list follows restarts and change notices, and startup errors are readable and free of URL credentials.
- Agent fixes from a production-readiness review: shared `Model` handed back clean after each run, run outcome no longer read from the caller's active exception, final results scoped to their run, queued events never dropped, async failures before output leave history clean, duplicate tool names rejected.
- Measured SDK versions moved to the newest releases inside the supported ranges (openai 2.54, anthropic 0.125, google-genai 1.75, google-cloud-aiplatform 1.165, together 2.42, xai-sdk 1.21, pydantic 2.14, httpx 0.29).
- CI workflow no longer uses the `runner` context in job-level `env`, which made GitHub reject the file.
- Token counts are consistent across providers: `reasoning_tokens` added, `output_tokens` always includes reasoning, and Together streams report usage by default.
- Together streams through the SDK's native `AsyncTogether` client; the background-thread bridge is removed.
- `History.from_exchanges(pairs, room=N)` rebuilds a history from saved question/answer pairs.
- `Agent(retry=RetryPolicy(...))` repeats model calls that fail before any output; broken-connection transport errors count as temporary.
- `Skills` extension: on-demand, composable instruction-and-tool bundles with optional per-skill final results.
- `Todos` extension: a todo list with required items that gate finishing; cache-friendly placement by default.
- Extension seam (`Agent(extensions=...)`, `Extension`), runtime `add_tools`/`remove_tools`/`instructions`, and `FinalAnswer` run-ending structured results.
- `Model(enforce_schema=True)` sends `json_schema` on OpenAI-compatible servers such as vLLM.
- Model diagnostic events share a `model_call_id`; `model.stream.end` includes the prompt.
- One agent loop behind `run`, `arun` and `astream`; `arun` and `Model.ainvoke` are drained streams.
- `tool_errors="return"` / `autotool(errors=...)` send tool failures to the model; new `tool_error` event.
- Guards: one agent run per `Model`; validated context compiler output; subagents receive the parent's abort.
- Quality gate verified on CPython 3.11 and 3.12 in addition to 3.13.
- `History(archive_limit=N)` bounds resolved recovery and failed-attempt evidence.
- Agent control: `task` state, `context` compiler, `Session.to_dict/from_dict`, `handoff`, `as_tool`/`subagent`.
- `Ledger`: append-only run record with storage sink, fork, replay and compare.
- Fixed: streamed agent responses now report `latency_ms`.
- Opt-in parallel tool dispatch: `autotool(parallel=True)` with `Agent(max_parallel_tools=N)`.
- `tool_end`, `ToolCallResult`, the execution journal and `agent.tool` logs report
  executor-only `latency_ms`; provider-visible receipts are unchanged.
- Tool results reach each provider in its native form from one uniform receipt: value-only
  content, JSON instead of Python repr, and native error marking where available.
- `ResponseMem.latency_ms` reports model-call duration; sync agent runs emit
  `ToolCallResult`, which now carries `error`.
- Provider-bound JSON text keeps non-ASCII characters literal by default;
  `synaptic.set_ensure_ascii(True)` restores escaping.
- Safe Model generation retries retain failed-attempt evidence independently of context.
- Context budgets are rechecked after result growth and before submission; recovery
  receipts survive truncation and serialization.
- Contradictory reconciliation IDs and ambiguous formats fail atomically.
- Wheel/sdist include typing metadata; installed consumer checks validate useful public
  types and reject invalid calls in core-only and selected optional installations.
- Tracked deterministic CI, contribution, security-reporting and release guidance added.

Existing 0.1.0 hardening work and previous review fixes remain described in
[migration notes](docs/migration.md) and [support](docs/support.md). No release publication is asserted here.
