# Runtime contracts

These contracts apply to the hardening follow-up. [Support](support.md)
separates local fixtures from live services; [migration](migration.md) lists changes.

## Model, tools and execution

A Model owns a scoped ToolRegistry and History by default. Share a registry explicitly
when appropriate; use `legacy_registry=True` only for the process-global compatibility
registry. An Agent owns a Session and its authorized tool set. Pass its tools or
registry explicitly. Model/History reject concurrent operations from different tasks
or threads. An Agent may make nested model calls in its owning task. Public field
mutation during a run is unsupported; use separate instances for concurrent sessions.

Tool definitions are immutable, and registry snapshots are read-only. Replace a
registration to change a definition. Explicit model bindings override registry tools;
conflicting explicit bindings require `replace=True`. A turn captures definitions
before generation, so a subsequent catalog change cannot rebind an already proposed
call to another function. MCP aliases resolve through `hub.resolve_alias(alias)` to
`ToolIdentity(server, tool)`; simple names retain `server__tool`, otherwise a bounded
SHA-256 alias is used. Collisions fail before publication.

`autotool` uses Pydantic 2, including resolved annotations, nested models/collections,
Optional/union, Literal and enums. Unsupported annotations and variadic/positional-only
signatures fail explicitly. Unannotated values use Any. Pydantic's normal conversion
rules apply; authorization sees the resulting JSON values, not unvalidated input.
Required fields stay required; Optional does not imply a default. Output annotations
are validated by the built-in executor and direct tool execution. MCP output schemas
validate successful structured content; behavioral annotations never grant permission.

`Tool.prepare(ToolCall(...))` captures a frozen Invocation. Defaults merge in this order:
Python signature defaults, missing top-level JSON Schema defaults, configured
`default_params`, then caller arguments. Callers may override configured defaults;
use policy to prohibit an override. Validate the signature/schema before policy.
Nested policy arguments are immutable; observers receive detached copies. Typed
function arguments and callable identity are privately captured for execution.
This is an API integrity boundary, not a sandbox against hostile Python introspection.

Inject an `Executor` with `execute(invocation)` and `async aexecute(invocation)` into
Model or Agent. The executor owns effects, cancellation and output validation if it
replaces LocalExecutor. `Model.propose`/`apropose` force autorun off; use
`model.astream(..., autorun=False)` for streaming proposals. No partial argument delta
is executable. Native IDs are retained, otherwise unique local IDs are generated.
Supply exactly one external result per ID with `model.supply_results(response, results)`.
A mapping keyed by call ID or a list of records with `call_id` may arrive out of order;
legacy ordered lists remain supported. Incomplete tool exchanges cannot be sent as
normal provider history until resolved. Neither MCP nor execution automatically
replays an uncertain tool effect.

Agent defaults to permissive execution of its registered tools. Set
`policy_required=True` and provide `permission(name, effective_arguments)` to require
a decision. Async permission is supported only on async paths. Denial returns a
correlated error result without an effect. Observer failures do not become policy.

## Async scheduling, outcomes and cleanup

LocalExecutor, Flow, Pipeline and EventBus run synchronous functions inline by default
to preserve thread affinity. Supply a `ThreadScheduler(workers=N)` explicitly to
allow blocking work in a bounded pool. Calls remain ordered; no implicit parallel
execution of tool effects is introduced. Capacity stays occupied until the actual
worker finishes, even if its awaiting task is cancelled. Close owned schedulers;
Python cannot forcibly stop an already-running thread. Provider media conversion
performs bounded reads (16 MiB, URL timeout 10 seconds); prepare/cache media outside
latency-sensitive loops. Every adapter, Together included, streams through
its SDK's native async API.

Session outcomes are `completed`, `failed`, `cancelled`, or `exhausted`. The compatible
successful state is `done`; unsuccessful states match their outcomes. `reset()`
returns a non-running session to idle while retaining history. Streaming interruption
retains accumulated Agent text/proposals with `extensions.incomplete=True`; Model does
so when automem is enabled. Effects start after generation finishes. Cancellation
propagates and owned stream iterators close. Consumers must close an abandoned async
iterator (`await stream.aclose()` or `contextlib.aclosing`). Cancellation during an
effect does not establish whether it happened. Resolve incomplete exchanges explicitly.

Registry and event subscriptions return handles with `.close()`. Registry callbacks
run after atomic publication; exceptions are reported without rollback, and reentrant
mutation is rejected. EventBus defaults to warning/reporting errors, offers strict
`errors="raise"`, and awaits async observers sequentially for backpressure. Strict
observer errors can interrupt after an effect; they do not roll it back. Diagnostic
sinks are best-effort and never a durable action journal. `Model.close()` disposes
subscriptions and sync clients; use `await model.aclose()` for async clients too.
Cleanup attempts all clients, reports grouped failures, and permits failed closes to retry.

## MCP lifecycle and limits

`load_server` prepares and validates the complete catalog, then atomically publishes
registrations and loaded names. A failed preparation retains the previous catalog.
A load in progress cannot republish after unload/close. `load_all` uses a finite
worker pool and returns each server's names or exception, retaining independent successes.
Defaults: 4 workers, 16 connections, 128 configured servers, 30-second operations,
300-second idle timeout, 1-second reconnect backoff. Idle eviction runs on the next
operation; capacity pressure evicts the least recently used idle connection. Active
connections are not evicted. Credentials/transports remain per server/session; no
cross-credential cache is shared. These are resource bounds, not throughput claims.

- `unload_server`: remove visibility and exact registrations; retain connection and
  already captured wrappers. This is not permission revocation.
- `disconnect_server`: reject new work while draining, then close transport; retain
  catalog so a later call may establish a connection.
- `remove_server`: drain/disconnect, remove configuration and catalog, invalidate wrappers.
- `add_server(server)`: register a server on a hub in use, subject to `max_servers` and
  unique names; a removed name may be reused, and tools published for the removed server
  raise `RuntimeError` instead of reaching the new one. It connects on `load_server`.
- `close`: stop new work, remove owned discovery/routing tools, attempt every session
  close; return grouped failures. A drain deadline still leads to a close attempt.

Calls capture the dispatch attempt, SDK session and owner task. Only a matching
failed dispatch may invalidate the current connection. Late success/failure/timeout
cannot destroy a replacement owner. A subsequent new call may reconnect after backoff;
a failed call itself is never retried. SDK contexts still enter/exit in their owner task.
Catalog limits apply after SDK decoding; they are not wire-frame memory limits.

## History and provider metadata

`ContentBlock` represents text/image/audio/resource references; bytes/persistence are
consumer-owned. Provider converters preserve supported image/audio references and
native tool IDs. Unsupported media fails through capability checks. Resource references
are portable in history but are not submitted to these provider adapters.
`History.to_dict()`/`from_dict()` use version 1. JSON-compatible results/extensions are
required for JSON encoding. A supplied token counter plus token_budget supplements the
count window; a complete call/results memory is removed as one unit. `on_truncate`
receives lost entries. Counters/policies must be reattached after deserialization.
Legacy `dedup_tools=True` removes old matching results; it is opt-in, lossy compaction,
not proof that identical arguments observed identical external state.

Finish reasons normalize to `stop`, `length`, `tool_calls`, `content_filter`, or `unknown`.
A differing native reason remains in `extensions.native_finish_reason`. SDK response IDs
are preserved where exposed; unknown usage is None and measured zero remains zero.
Native SDK exceptions retain their types/context. Retry classifies transport/timeouts,
HTTP 408/429/5xx and recognized SDK transient errors, without classifying authentication,
argument validation or programming errors as transient.

## Incremental execution and cancellation

Every Model autorun and Agent batch publishes receipts to `ResponseMem.tool_results`
**by call ID after each successful call, before observers or the next call**. If a
later dispatch, output validation, observer, or cancellation fails, previous receipts
remain available. Model also exposes the response as `last_response`, including when
`automem=False`; an Agent always retains its partial response in Session history.
Model autorun now raises execution failures and stops the batch instead of returning
an error and proceeding to further effects. Unknown/blacklisted Model tools and policy
denials still produce correlated error records without starting an effect.

`response.tool_outcomes` returns a detached snapshot of
`extensions.execution = {"version": 1, "calls": {call_id: outcome}}`. Each outcome
contains the name and status:

| Status | Evidence |
| --- | --- |
| `not_started` | Synaptic has not admitted this call's effect |
| `started` | Execution has been admitted; completion is not yet known |
| `succeeded` | A validated result was received and saved |
| `denied` | A correlated rejection was saved without executing the tool |
| `uncertain` | Execution had started when control was lost; effects may have happened |
| `reconciled` | The consumer supplied an authoritative result |

History format remains version 1; extensions preserve partial outcomes and receipts
through JSON serialization. Results must be JSON-compatible. A snapshot of `started`
work is not evidence of completion. Interrupted batches retain `extensions.incomplete`
and the exception class in `extensions.execution_error`. Provider continuation rejects
incomplete responses, even when every call has a receipt but a final observer failed.
`model.supply_results`/`complete_tool_call` explicitly acknowledge the entire exchange;
include existing receipts unchanged and resolve every remaining ID. Conflicting
replacement of a known receipt is rejected, including positional-list replacement.
Execution helpers reject previously recorded/admitted calls; no recovery path replays
completed or uncertain effects. Reconciliation is an application decision, not a retry.

`abort` is accepted by Model invoke/ainvoke/astream and Agent run/arun/astream.
Synaptic checks it before generation, after generation, after awaited permission and
observation, between calls, and at the local worker's effect boundary after scheduler
admission. Task cancellation propagates. A token cannot preempt a blocking function;
the next boundary observes it and preserves any receipt already received. A worker
that has already started may outlive its cancelled awaiter and stays `uncertain` until
consumer reconciliation; late completion is not invented as a confirmed receipt.

External executors are conservatively admitted when handed an Invocation. They own
remote effects, idempotency, output validation and cancellation after that handoff.
A cooperative executor may declare `manages_admission=True`, call
`invocation.check_cancelled()` after its queue/permission waits, then call
`invocation.begin_effect()` immediately before remote submission (or
`invocation.execute()` for the captured local callable, which gates and begins itself).
Do not call both begin_effect and execute for the same effect. The gate rejects a
second begin. This permits truthful `not_started` reporting for cooperative queues;
opaque executor cancellation remains `uncertain`. Synaptic cannot stop external code
that ignores the gate or prove that a remote request was not accepted. No durable
exactly-once or process-crash recovery guarantee is made by this in-memory journal.

## Integration ownership: attempts, context and recovery

`Retry(Model(...))` owns each eligible generation attempt and holds the Model history's
operation guard through backoff. With autorun disabled, failures before any provider
output are archived in `history.failed_attempts`, not normal conversation context.
Each record retains incomplete/error metadata and `extensions.attempt_input` (prompt,
role and media references). This archive also exists with automem disabled; automem
controls conversation writes, not retry diagnostics. Repeated failures, cancellation
and deadlines preserve these records. A successful retry adds only one normal exchange.

A first provider chunk, even when collected internally by ainvoke, closes the replay
window. Synchronous generation returning a response also closes it. Visible/partial
output is not repeated; autorun effects remain non-retryable. Existing incomplete
execution is still rejected before generation, regardless of retry policy. Retry never
clears unrelated history or previous receipts. Generic retry targets retain their
caller-responsible contract and do not acquire Model's attempt archive semantics.

History separates three collections:

- `entries`: the count/token-bounded context projection submitted to providers.
- `recovery`: independently retained tool exchanges and incomplete responses, including
  entries dropped from context. Current-context exchanges share the same object here.
- `failed_attempts`: invisible, effect-free failed Retry generation records.

Framework receipt publication and external reconciliation enforce attached History
budgets immediately. `effective_mems()` and Model's pre-provider check enforce them
again, including after later object growth. Truncation removes whole entries (a call
and its results remain one exchange). A single oversized exchange is omitted entirely
from provider context with the existing truncation callback/warning. Its receipts remain
in recovery. Unresolved recovery blocks continuation even when omitted from context;
reconcile that response explicitly before proceeding. The token budget bounds only
history under the supplied estimator, not instructions, the current prompt, provider
framing, or total process memory. It is not a claim of measured provider token usage.

Recovery and failed-attempt records are not automatically pruned by context budgets.
Consumers own their persistence, retention/access policy and eventual disposal; deleting
these records deliberately abandons that recovery evidence. Histories may contain
sensitive prompt/tool data. Detached observer copies cannot enforce the original
history's budget. New readers accept old history v1 records and add optional `recovery`
and `failed_attempts` sections. Do not round-trip these records through older releases
that do not preserve those sections. Counters/budget policies must still be reattached
after restoration; archive objects and active entries are restored without stale aliases.

Reconciliation validates all identities before changing receipts or outcomes. Mapping
keys must match any embedded call_id; tagged lists must be entirely tagged, unique and
match the complete proposed ID set. Mixed tagged/positional lists, missing/unexpected IDs,
invalid IDs and contradictory mappings fail atomically. Untagged complete positional
lists remain supported. Recorded partial results require explicit IDs; ambiguous legacy
partial lists and malformed restored identities are rejected. Canonical identity follows
the proposal set, so arbitrary embedded payload IDs cannot bypass receipt immutability.

## Tool timing and provider JSON text

- `tool_end` observers receive a detached receipt copy with integer `latency_ms`. It
  measures the executor call only, on a monotonic clock; preparation, `tool_start`
  observers and permission policy are excluded. Denied calls report 0.
- The value is journaled as `extensions["execution"]["calls"][id]["latency_ms"]` for Agent
  and Model one-shot dispatch when an executor ran. It is optional: reconciled, legacy
  and unregistered-call records have none. `ToolCallResult.latency_ms` and the
  `agent.tool` log event carry the same number.
- Receipts in `tool_results` are unchanged and remain the only tool data sent to providers.
- A call that raises ends the batch without `tool_end`, so it has no latency record.
- JSON text that Synaptic builds for providers (Chat Completions tool arguments/results,
  xAI arguments/results/schema, Claude and xAI structured-output text) keeps non-ASCII
  characters literal. `synaptic.set_ensure_ascii(True)` restores escaping process-wide.
  The internal `dedup_tools` key and diagnostic writer are unaffected.

## Uniform receipts, native provider tool results

Synaptic keeps one receipt shape in history: `{"name", "call_id", "result" | "error"}`.
`providers/_results.py` is the only reader; each adapter wraps the value the way its SDK
is meant to be used, and correlation travels only in the provider's own call-ID field.

| Adapter | Correlation | Success content | Error content |
| --- | --- | --- | --- |
| Chat Completions (OpenAI-compatible) | `tool_call_id` | string as-is, otherwise JSON | `{"error": message}` JSON |
| Claude | `tool_use_id` | string as-is, otherwise JSON | message with `is_error: true` |
| Gemini | `FunctionResponse.id` and name | `{"result": value}` | `{"error": message}` |
| Vertex | function name (SDK has no ID) | `{"result": value}` | `{"error": message}` |
| xAI | `tool_call_id` | string as-is, otherwise JSON | `{"error": message}` JSON |

- `name`/`call_id` are no longer repeated inside tool content. Plain string results are
  not JSON-quoted, so `set_ensure_ascii` affects only structured values and arguments.
- A dict that is not a receipt (no `result`/`error`) is sent whole.
- `ResponseMem.latency_ms` is the model-call duration set by the runner for invoke,
  ainvoke and astream, visible to `step_end` observers. It is not serialized; restored
  and hand-built responses report None.
- Synchronous agent runs emit the `ToolCallResult` signal like async runs. Signal
  handlers on that path must be synchronous. `ToolCallResult.error` carries the receipt's
  error message, or None.

## Parallel tool dispatch

- Opt-in twice: the tool carries `metadata["parallel"]` and the Agent has
  `max_parallel_tools > 1`. Default behaviour is unchanged sequential dispatch.
- Applies to `Agent.arun`/`astream`. `Agent.run` and Model one-shot dispatch stay sequential.
- Consecutive marked calls form a batch bounded by a semaphore; unmarked, unknown or
  blacklisted calls run alone and separate batches.
- Receipts are appended in call order after the batch settles, never completion order,
  so positional and call-ID correlation both hold. `tool_end`, signals and logs follow
  in call order. `tool_start` observers and permission policy run concurrently per call.
- If a call fails, its siblings run to completion and their receipts are recorded; the
  failed call is journaled `uncertain`, the response is marked incomplete and the first
  failure in call order is raised. Cancelling the run cancels the whole batch.

## Run ledger and replay

- `synaptic.Ledger` appends ordered entries (`seq`, `at`, `kind`, `session_id`, data) and
  never edits or removes them. Reads return deep copies. Appends are thread-safe.
- `Agent(ledger=...)` or `ledger.attach(agent)` records `run_start`, `input`, `model`,
  `tool_start`, `tool_end`, `run_end`. Lifecycle entries are written directly by the
  agent; model and tool entries arrive through the agent's EventBus, so they follow its
  observer-failure policy. One ledger per agent at a time; `attach` returns a subscription.
- `sink(entry)` is the storage hook. Sink failures warn (`RuntimeWarning`) and do not
  interrupt the run or remove the in-memory entry.
- `fork(seq)` copies a prefix. `synaptic.run.replay`/`areplay` feed each recorded run's
  first input to another agent and return a new ledger; effects are really executed and
  media inputs are not re-sent. `compare` reports both summaries and integer deltas.
- The ledger is evidence, not state: resume and reconciliation still use History.
- Streamed agent responses now carry `latency_ms` like `run`/`arun` responses.

## Task state, context compilation, resume, handoff and delegation

- `Session.task` is a consumer-owned JSON-compatible dict, exposed as `Agent.task`.
  Synaptic never reads or writes it. `Session.to_dict()`/`from_dict()` (version 1) carry
  id, history, metadata, task and outcome; a restored session is always `idle`.
  History construction options (size aside) and compilers are not serialized.
- `History.compiler(mems) -> mems` projects the provider context after budgeting and
  deduplication, on every `effective_mems()` call. Canonical entries, recovery records
  and continuation checks are unaffected. `Agent(context=fn)` installs
  `fn(entries, task)` on the session history at each turn boundary.
- Resume is `Agent(..., session=restored).run(None)`. Unresolved exchanges still block
  continuation after restoration. No effect is replayed.
- `Agent.handoff(model)` is applied at the next turn boundary (including the first turn
  of the next run). Tools are unbound from the previous model and bound to the target;
  the target receives the session history. An active target raises at that boundary and
  fails the run. The in-flight response is not interrupted. Recorded as `agent.handoff`
  on the logging bus and `handoff` in the ledger.
- `Agent.as_tool` / `subagent` wrap an agent or factory as a Tool taking `task: str` and
  returning the final message. Factory delegates are marked parallel-safe; single-agent
  delegates are not. Delegate failures and budget exhaustion surface as tool failures.
  Parent cancellation propagates through task cancellation, and the parent's `abort`
  event is passed to the delegate (see the later section on run guards).

## Bounded evidence archives

`History(archive_limit=N)` bounds `failed_attempts` to the newest N and removes the oldest
`recovery` records beyond N, but only records that are resolved (not incomplete, one
result per call) and no longer in `entries`. Unresolved records are retained regardless,
so continuation checks cannot be bypassed by eviction. Pruning runs in
`enforce_budget()`. The default None keeps the previous unbounded behaviour. The limit
is serialized as `archive_limit` only when set; restoration lists in-context records
before out-of-context ones, which does not affect what is prunable.

## One agent loop, returned tool errors and run guards

- `agent/_loop.py` holds the only agent loop, as a plain generator that requests a model
  call or a tool batch. `Agent.run` drives it synchronously with `Model.invoke`;
  `Agent.astream` drives it with the streaming runner; `Agent.arun` drains that same
  driver and returns the final response. `Model.ainvoke` is likewise `astream` drained.
- Consequences for `arun`: `text_delta` and stream signals now fire; text-mode protocol
  retries apply; a failure before or during generation leaves the same partial,
  incomplete response in history that `astream` leaves.
- `Agent(tool_errors="raise"|"return")`, overridable per tool with `metadata["errors"]`
  (`autotool(errors=...)`). In `return` mode an `Exception` from the executor becomes the
  receipt `{"name", "call_id", "error": "<Type>: <message>"}`, journal status `failed`,
  followed by the normal `tool_end`, signal and log. Cancellation is never converted.
  Preparation and policy failures still raise.
- In `raise` mode `tool_error(call, receipt_with_latency)` is emitted before the exception
  propagates; no receipt is recorded and the call stays `uncertain`.
- `failed` joins `succeeded` and `denied` as a settled status that reconciliation keeps.
- A Model drives one agent run at a time. Starting a run, or handing off, onto a Model
  already driving another agent raises `RuntimeError`.
- The dispatching agent's `abort` event is visible to delegation tools through a context
  variable and passed to the delegate's run.
- `History.effective_mems()` rejects compiler output that is empty, contains non-Memory
  items (`TypeError`) or contains a tool exchange without all results (`ValueError`).
- Ledger `input` entries record string media references; replay passes them back.
- The Claude adapter names tools by `Tool.name`.

## Schema enforcement choice and correlated model diagnostics

- OpenAI-family adapters carry `enforce_schema`: default True for OpenAI, False for
  Universal OpenAI and DeepSeek. `Model(enforce_schema=...)` overrides it. True sends
  `response_format: {"type": "json_schema", "json_schema": {"name": "response", "schema": ...}}`
  when a schema is present; otherwise `json_object`. Other providers ignore the option.
- Every model diagnostic event has `model_call_id`, unique per model call and shared by
  the start, chunk and end events of one stream. It survives event truncation.
- `model.stream.end` additionally carries `prompt` and `role`; payload fields remain
  subject to the bus `payloads` setting.

## Extension seam, runtime API and final answers

- `Agent(extensions=[...])` attaches `Extension` instances (one agent each). Per turn the
  agent merges their `tools()` over the registry's tools, sets the model instructions to
  the base text plus each `instructions()` joined by blank lines, and applies each
  `context()` after any `Agent(context=...)` compiler. Per-extension state lives in
  `Session.extensions[name]` and is serialized only when non-empty (session version 1).
- `model.instructions` is managed by the agent only when it has extensions or
  `agent.instructions` was assigned; otherwise direct assignments to the model persist.
- `agent.add_tools`/`remove_tools` act on the agent's registry. `agent.finish(output,
  name, data)` requests the run to end after the current tool batch; `agent.notify`
  queues events delivered after the batch; `agent.pending_calls` lists the calls of the
  response being dispatched; `agent.blockers(final)` collects refusal messages.
- Loop order after a tool batch: a requested finish ends the run; otherwise tool calls
  continue it; otherwise extension refusals are added as one `user` message and the run
  continues; otherwise it ends. Refusals use the normal turn budget.
- `FinalAnswer` validates in two places: the declared schema at preparation and the
  Pydantic class inside the tool. Its tool always returns errors to the model. A valid
  call records the receipt `"accepted"`, so the exchange is complete, then ends the run.
  `ResponseMem.output`/`output_name` are set on the returned response and not serialized;
  the JSON form is `Session.extensions["final"]`.
- With `tool_errors="return"` (or a tool marked so), preparation failures are now also
  returned: an unknown or blacklisted tool name and arguments that fail validation
  become `failed` error receipts with no `tool_start`. Policy failures still raise.
- Text/signal mode is unsupported for extensions.

## Todo lists

- `Todos` state is `Session.extensions["todos"] = {"items": [...], "next": n}`; items are
  dicts with `id`, `text`, `required`, `status`, `note`, `skippable`. Constructor items
  get ids `r1..rN` (or their own `id`); model-added items get `t1..`. Seeding skips ids
  already present, so restoring does not duplicate or reset items.
- `before_finish` refuses while any required item is neither `done` nor `skipped`, for
  plain-text endings and final-tool calls alike. Skipping a required item needs
  `skippable=True`. Tool misuse (unknown id, invalid status, forbidden skip) is returned
  to the model as an error.
- `placement="message"` appends one `user` message through the context projection on
  every request; `"instructions"` appends the rendered list to the instructions. The
  list is never written to history in either mode.

## Skills

- `Skills` state is `Session.extensions["skills"] = {"loaded": [names in load order]}`.
  Attaching to a session whose loaded names are not among the provided skills raises.
  A skill with `todos` requires a `Todos` extension on the same agent, checked at attach.
- `load_skill` (and `Skills.load`) appends the name, adds the skill's todos with ids
  `<skill>:<n>`, and queues `skill_loaded`. The effect is visible from the next turn
  because tools and instructions are re-read at each turn boundary. Built-in extension
  tools are never marked parallel-safe, so each is an ordering barrier in a batch.
- Tool-name clashes are checked at load time against every tool the agent currently
  offers, or at attach across all skills when `preload_tools=True`.
- Instructions are the catalog followed by `## Skill: <name>` sections in load order;
  earlier text is never modified by a load.
- Per-skill finals are `FinalAnswer` instances named `final_<skill>`, offered once the
  skill is loaded (always, with `preload_tools`, but refused until loaded). Required
  finals of loaded skills produce one refusal naming all of them; any one satisfies it.

## Agent-level retry and transport errors

- `Agent(retry=RetryPolicy)` governs each model step. Sync steps (no visible output
  until return) may always repeat; streamed steps repeat only if no chunk was received.
  Cancellation and non-`Exception` errors never repeat. The policy's deadline is measured
  per model step. A repeated attempt leaves no record in history.
- `transient()` additionally matches any error with `TransportError` in its class
  hierarchy (by name). Status-less `APIError` remains non-transient.
- `synaptic.run` exports `RetryPolicy` and `transient`.

## Token counts

- `ResponseMem` and the final `ResponseChunk` carry `input_tokens`, `output_tokens` and
  `reasoning_tokens`. `output_tokens` includes reasoning for every provider;
  `reasoning_tokens` is a subset of it, or None when not reported separately.
  Normalisation lives in providers/_usage.py (chat, gemini, xai).
- Streams request usage: OpenAI-family adapters merge `include_usage: True` into the
  caller's `stream_options`; Together merges it into `extra_body["stream_options"]`.
  Caller-supplied keys, including `include_usage: False`, are kept.
- History v1 entries gain an optional `reasoning_tokens` key, written only when the value
  is not None. Readers older than this change reject entries that contain it.
- Ledger `model` entries, `summary()`, `TurnComplete` signals and model diagnostic events
  include `reasoning_tokens`.

## Corrections from the production-readiness review

- Run outcome comes from the driver's own exception, not `sys.exc_info()`: a run started
  inside an `except` block that completes is `completed`. Closing `astream` after the
  result chunk of a final-tool run is also `completed`.
- `_release` restores `model.instructions` to the agent's base and unbinds extension
  tools at the end of every run and when handing off away from a model.
- `Session.extensions["final"]` is removed at run start and written only when the run
  ends through `agent.finish`; a failed batch that called `finish` leaves none.
- `arun`/`astream` no longer add an empty incomplete response when a model call fails
  before any chunk, matching `run`; the session stays resumable.
- `notify` events are flushed after every tool batch including failed ones, and at run
  start for events queued while idle; they are no longer discarded.
- In a parallel batch, `tool_end`, signals and logs are emitted for calls that completed
  before the first failure is raised.
- Extension context projection chains a consumer-set `History.compiler` and is undone
  when another agent runs on the same history.
- Duplicate tool names across registry and extensions raise `ValueError`; extensions
  with signal mode raise `ValueError`.
- A delegate's `BudgetExceeded` is re-raised to the lead as `RuntimeError`; a delegate
  that ended through a final tool returns that result's JSON form.
- Replay takes a run's prompt only from an `input` entry recorded before its first
  `model` entry; a ledger records only while it is the agent's attached ledger.
- `Todos` seeds its constructor items per session on first use.
- `Todos(model_items=)`: items from `todo_add` are created `required=False` for
  `"optional"` (default), `required=True, skippable=True` for `"skippable"` and
  `required=True, skippable=False` for `"required"`; `before_finish` then treats them
  like constructor items.
- `MCPHub.add_server` clears the hub's learned state for that name (reconnect backoff,
  idle time, revive lock), so a name that was removed starts as a new server.

## MCP hub recovery, timeouts and catalog freshness

- **Errors.** A server that fails to start raises `MCPTransportError` naming the server
  and the innermost cause, with URL credentials and query strings removed and the
  original exception not chained. A missing SDK still raises `ImportError`. A server
  not ready within `connect_timeout` raises `MCPConnectTimeout` (both a transport error
  and a `TimeoutError`). `MCPTimeoutError(dispatched=...)` covers deadlines: no free
  hub slot (`dispatched=False`, nothing sent), a tool call exceeding `request_timeout`,
  and an operation exceeding the hub `timeout` after it started (both
  `dispatched=True`, outcome unknown).
- **A slow call is not a dead connection.** A request timeout fails that call only;
  the connection, other in-flight calls and the server process are untouched, and no
  backoff is armed. Transport failures still invalidate the connection.
- **Recovery.** Loading, refreshing and calling all reconnect a failed session, once
  per server however many callers arrive together. Every connection failure, including
  a failed reconnect, arms `reconnect_backoff`; during it calls fail fast without
  starting the server.
- **Deadlines.** Waiting for a hub slot and running the operation each get the full
  hub `timeout`; queue time no longer eats into the call. `MCPHub(request_timeout=,
  connect_timeout=)` set the per-call and per-start limits (defaults 30s and 10s).
- **Catalog freshness.** After a reconnect or a `tools/list_changed` notification the
  hub re-reads the server's tools and republishes them at the end of the next call on
  that server; a failure to do so is reported as an `mcp.refresh_failed` diagnostic
  and does not change the call's result. The `mcp_load_server` routing tool refreshes
  a server that is already loaded.
- **Isolation.** An idle connection whose close fails is dropped from the connection
  count and reported (`mcp.evict_failed`); it no longer blocks other servers.
- `repr()` of server definitions omits `headers` and `env`. `remove_server` on an
  unknown name raises `ValueError`.
- A run may start on a session in any state except `running`; `reset()` is no longer
  required between runs. Unresolved tool exchanges still block continuation.
- MCP: a server whose start failed no longer occupies a connection slot, and
  overlapping `disconnect` calls keep the draining flag until the last one ends.

## Journal (opt-in persistence)

- Resolution order for the journal that applies: the owner's own (`Agent.journal`,
  `Model.journal`), then the context-scoped one (`Journal.scope()`), then the process
  default (`synaptic.persist`). With none, recording is a no-op.
- Entries: `{"v": 1, "id", "seq", "at", "kind", <correlation>, <fields>}`. Correlation is
  the diagnostic correlation context (`run_id`, `session_id`, `call_id`, consumer labels).
  `seq` is per Journal object; stores preserve append order.
- Model entries are written in `core/_runner.invoke` and `core/_model_stream.astream`,
  the paths every adapter uses (`ainvoke` and `Agent.arun` drain `astream`):
  `model_request` before the provider call, then exactly one of `model_response` or
  `model_error`. A retried call produces one request/outcome pair per attempt.
- Tool entries: `tool_call` after policy and admission and before the executor; then
  `tool_result` or `tool_error`. Denials, unknown tools and invalid arguments produce
  `tool_error` without a `tool_call`. Model one-shot dispatch records the same kinds.
- Agent lifecycle facts are written through the same call that feeds the Ledger, so
  both carry `run_start`, `input`, `handoff`, `retry`, `final`, `run_end`. Events queued
  with `notify` are recorded as `event` when delivered. `session_snapshot` is written
  after `run_end` when `snapshots` is on.
- MCP diagnostic events (`mcp.*`) are mirrored with `.` replaced by `_`; they use the
  scoped or process journal, not an agent's own.
- Cleaning: values become JSON-compatible; keys matching the credential pattern are
  redacted; `secrets` are replaced in every string; no truncation. With
  `payloads=False`, top-level content fields are omitted.
- Failure: a store or redaction error increments `Journal.failures` and warns
  (`RuntimeWarning`), or raises `JournalError` when `strict`.
- `Store` is `append(entry)`, `read(**filters)`, `close()`. Filters match top-level
  fields by equality, or membership when given a list. `SQLiteStore` commits each entry
  (WAL, synchronous NORMAL) and indexes kind, run, session, model-call and call IDs.
- `Buffered(store)` queues entries and writes them in order on one daemon thread, which
  also awaits stores whose methods are coroutines. A failed append leaves the entry at
  the head of the queue and waits `retry_after` before retrying; reads and close run on
  the same thread after the queue drains. `flush()` without a timeout returns False
  instead of waiting on a failing store. Overflow beyond `max_pending` drops and counts
  new entries, or blocks. `strict` with a buffered store raises `ValueError`.
- `Journal(on_error=, retry_after=)`: on a failed inline write the handler replaces the
  warning (its own errors are swallowed) and writes are skipped for `retry_after`
  seconds, counted in `Journal.dropped`.

## Prompt caching and cached-token counts

- `ResponseMem` and the final `ResponseChunk` carry `cached_tokens` and
  `cache_write_tokens`, both subsets of `input_tokens`, None when not reported. History
  writes them only when known; ledger `model` entries and `summary()`, journal
  `model_response` entries and `usage()`, and diagnostics include them.
- Anthropic `input_tokens` is now input plus cache reads plus cache writes.
- `Model(prompt_cache=...)` sets `adapter.prompt_cache`. Claude adds
  `cache_control: {"type": "ephemeral"}` to the last tool, the system prompt (sent as a
  text block) and the last block of the last message. OpenAI sends a string value as
  `prompt_cache_key`; xAI as `conversation_id`. Other adapters ignore it.
- The Claude adapter sends `temperature` only when the installed Anthropic SDK's
  `messages.create` accepts it (SDK 2 removed it).
- tests/test_sdk_signatures.py asserts that every argument each adapter sends is
  accepted by the installed SDK method.

## Cost, budgets and fallback

- `Price.cost` charges `input - cached - cache_write` at the input rate, cached and
  written tokens at their own rates (defaulting to input), and output at the output
  rate, per million. `Prices.price` picks the longest key the model name starts with.
- `agent.spent` is reset at run start and updated after each model response and tool
  batch; cost uses the budget's prices, else the journal's. `run_end` carries `spent`.
- `Budget.check` runs before each model call and after each step's accounting, raising
  `BudgetExceeded` (outcome `exhausted`). The in-flight step is never interrupted.
- Fallback applies where retry applies: a model call that raised an `Exception` other
  than `ValueError`/`TypeError` before any chunk, after `_retry_pause` declined. The
  agent switches with the handoff mechanism, rebinds tools and repeats the call with a
  fresh retry allowance. `_start` returns to the primary model when fallbacks are set.
  A model already owned by the current run may be switched to.

## Compaction

- Opt-in. `Compactor.compact/acompact(history, focus=None, force=False)` mutates
  `history.entries`: `[summary] + kept`, or with `kind="truncated"` `[earlier summary,
  if any] + kept`. It returns `None`, changing nothing, when nothing can be covered or,
  without `force`, when `policy.total(entries) < policy.trigger`.
- A summary memory is a `UserMem` with `SummaryFormat.role`, message
  `prefix\nopen\nsummary\nclose`, `created` of the last covered entry, at index 0; it is
  recognised by type and prefix. An existing one is passed to the summarizer as
  `previous`, not transcribed, and replaced. After a failed summary the existing object
  is left in place unchanged.
- Cut: the first kept index is the smallest whose tail fits `keep_tokens`, never past
  the newest entry or the first unsettled `ResponseMem` (results missing, `incomplete`
  or `paused`), then moved forward to a `UserMem` if at least half of `keep_tokens`
  remains kept. Entries are never split, so calls stay with results and provider
  reasoning state with its turn.
- `policy.total`: `input_tokens + output_tokens` of the newest response that has them and
  is not marked, plus that response's tool results and later entries by
  `policy.count`; otherwise the sum of `policy.count`. Kept responses get
  `extensions["usage_stale"] = True` at compaction, since their counts describe the
  context before it.
- Summarizer failure (an exception, or no text) never propagates; `CancelledError` and
  other `BaseException`s do. A `Model` summarizer is called through `invoke`/`ainvoke`
  with an empty history and empty instructions, restored afterwards; one that is
  driving an agent run is refused.
- `Compaction` (extension, state `Session.extensions["compaction"] = {"tokens_after",
  "count"}`) compacts in `before_turn` when `total >= trigger` and `total >=
  tokens_after + min_gain`, or when requested. It emits `compaction_start(info)` then
  `compaction_end(record)` or `compaction_failed(record)`, writes a `compaction` ledger
  and journal entry, and calls `on_record(record)`.
- `CompactionRecord.id` is a hash of kind, covered count and summary: the same input
  and summarizer output give the same record.
- Extensions gain `before_turn()` and `abefore_turn()` (default: call `before_turn`),
  run by the drivers at each turn boundary after steered input is applied, not while a
  resumed tool call is being settled.

## Tool progress

- `synaptic.progress(fraction=None, message=None, partial=None)` reports to the
  `ProgressSink` bound, through a context variable, to the tool call executing in the
  current context; it returns `False` and does nothing when there is none. The binding
  follows worker threads started by `ThreadScheduler` and tasks created inside the tool.
- The agent emits `tool_progress(call, report)` with `report = {"call_id", "name",
  "fraction", "message", "partial"}`; `fraction` is clamped to 0–1. With `run()` it is
  emitted inline from the tool's thread. With `arun()`/`astream()` reports are queued
  to the event loop and delivered by a per-call task in order; that task is drained
  before the call returns or raises, so every report precedes `tool_end`/`tool_error`.
- Progress is not written to history, receipts, the ledger or the journal.
- `MCPSession.call_tool` passes the SDK a progress callback that forwards to the sink
  current when the call was made.

## Approvals

- A permission callback may return `Approval(allow=True, reason=None, args=None)` (frozen;
  `Approval.deny(reason)`, `Approval.edit(args, reason=None)`); any other value is read
  by truthiness as before. A callback that declares `call_id` or `**kwargs` is called
  with `call_id=`; others keep the two-argument call.
- Denied: receipt error `Permission denied`, or `Permission denied: <reason>`; status
  `denied`, latency 0.
- Allowed with `args`: the call is prepared again with those arguments under the same
  call ID and execution scope. A failure there yields the receipt error
  `Edited arguments rejected: <Type>: <message>` with status `denied`, regardless of
  `tool_errors`; nothing runs. The response's `tool_calls` are not rewritten.
- `approval_requested(call)` and `approval_resolved(call, approval)` are emitted, and a
  journal `approval` entry written, only when a callback exists and the call was not
  already approved through `resume(approve=True)`. The journal `tool_call` entry
  records the arguments actually executed.

## Steering

- `Agent.steer(message, role="user", *, images=None, audio=None)` appends a `UserMem`
  to `Session.pending` and returns; it never touches the model or history itself, so it
  is safe from another task or thread. It raises `NotRunning` (a `RuntimeError`) unless
  the session state is `running`; a paused session is not running.
- The loop moves pending input into history, in order, at every turn boundary: before
  the cancellation-checked budget check and model call of each turn, and once before
  the prompt at run start. While a resumed tool call is being settled nothing is added
  until the following turn. It then asks the driver to emit `steer_applied(count)`.
- A response without tool calls does not end the run while input is pending; the next
  turn counts against `max_turns`. A run ended by a tool-requested result, an error,
  cancellation or exhaustion leaves the input pending.
- `Session.to_dict()` writes `pending` only when non-empty (session version 1), in the
  history entry encoding; `from_dict` restores it.
- Ledger and journal record `steer` (`prompt`, `role`), distinct from `input`, so replay
  does not take steered text for a run's prompt. Replay does not reproduce steering.

## Pause and resume

- `Pause(prompt, **data)` derives from `BaseException`. Raised from an executor or a
  permission callback, it interrupts the batch; `ExecutionState.interrupt` marks the
  running call, or else the first call not yet started, `paused` and stores
  `extensions["paused"] = {"call_id", "name", "prompt", "data"}` on the response, which
  stays `incomplete`. Other running calls become `uncertain` as on any interruption.
- Drivers convert `Pause` into a normal return (or a final chunk for `astream`) with
  session outcome and state `paused`, a `paused` event and ledger/journal entry, and a
  session snapshot.
- `resume(value, approve=)` re-enters the loop at a `resume` step: `settle` records the
  receipt (`result`, or `error` for `approve=False`) in call order, or for
  `approve=True` returns the call to `not_started` and exempts that call ID from policy;
  the remaining not-started calls are dispatched without re-announcing the response,
  then the loop continues with the next model call.
- Continuation checks treat a paused response like any unresolved exchange.
- A delegate that pauses raises `Pause` in its lead's delegation tool.

## Reasoning text

- `ResponseChunk.reasoning` carries a reasoning delta on non-final chunks and the full
  text on the final chunk; `ResponseMem.reasoning` holds the full text. History writes it
  only when non-empty; it is not part of provider context. `Agent` emits
  `reasoning_delta`; the journal records it on `model_response` as a payload field.
- Gemini parts with `thought=True` are reasoning, no longer answer text.

## Provider reasoning state

Some providers require opaque reasoning state to be returned with a tool-call turn.
Synaptic keeps it in `ResponseMem.extensions` (JSON-safe, so it survives history,
session and journal round-trips) and the adapter that produced it sends it back.

- Claude: `extensions["claude_blocks"]`, present only when the reply had thinking, lists
  the reply's content blocks in order: `thinking` (text and signature) and
  `redacted_thinking` (data) verbatim, `text` and `tool_use` by position. A tool-call
  turn is replayed in that order with the thinking blocks unchanged. A thinking block
  without a signature is not replayed.
- Gemini: `extensions["gemini_thought_signatures"]` maps call ID to the base64
  signature of each function call that had one; Vertex uses
  `extensions["vertex_thought_signatures"]`. The signature is replayed on the same call.
  When the key is absent the turn came from elsewhere, and its first call is sent with
  the placeholder `skip_thought_signature_validator`.
- Removing or editing these entries removes the guarantee; other providers ignore them.
- Vertex: parts are read by the field that is set, so replies with function calls no
  longer raise; parts marked `thought` are reasoning.

## OpenTelemetry store

`OpenTelemetryStore.append` maps `run_start`/`run_end` to an `agent.run` span keyed by
session ID, `model_request` with `model_response`/`model_error` to `model.call` keyed by
model-call ID, and `tool_call` with `tool_result`/`tool_error` to `tool.call` keyed by
call ID; span times come from the entries' `at`. A run started while a tool span with
its `call_id` is open becomes that span's child. Other kinds become events on the run
span. Outcomes other than `completed` and `paused` set error status. `read` returns an
empty list; `close` ends spans still open. `opentelemetry-api` is imported lazily and is
the `otel` extra.

## MCP resources and prompts

`MCPSession.request(label, send)` is the single request path (tools, resources, prompts):
connect, per-request deadline, error classification and connection invalidation.
`list_resources` and `list_prompts` follow pagination cursors (up to 20 pages) and return
plain JSON items; `read_resource` and `get_prompt` return the result as plain JSON. The
hub methods run inside a hub operation and revive a failed session first.
`resource_tools()` returns four unregistered tools whose errors are returned to the
model. Resource subscriptions and change notifications are not handled.
- `Skills(allow_unload=True)` offers `unload_skill`; `Skills.unload` removes the name
  from the loaded list, queues `skill_unloaded` and leaves todos and history untouched.
- A single tool call is implemented once as a step generator in agent/_toolcall.py
  (`_steps`), driven synchronously by `_timed` and asynchronously by `_atimed`; an
  exception from an observer, the policy or the executor is thrown back into the
  generator at the point it yielded.
