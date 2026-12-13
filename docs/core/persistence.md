# Core: Persistence (the journal)

Synaptic can record everything a run does: every model call with what was sent and what
came back, every tool call, error, retry, token count and timing. It is **off unless you
turn it on**, works the same for every provider and model, and adds no dependency.

```python
import synaptic

journal = synaptic.persist("runs.db")     # SQLite file; use "runs.jsonl" for a line file
agent.run("Summarise the open tickets")   # run models and agents as usual

journal.entries(session_id=agent.session.id)   # everything that happened, in order
journal.usage()                                # totals: calls, tokens, time, errors, retries
synaptic.persist(None)                         # off again
```

## Turning it on

| Scope | How |
| --- | --- |
| Whole process | `synaptic.persist(store_or_path, **options)` |
| One block of code | `with journal.scope(): ...` |
| One agent or model | `Agent(model, journal=journal)` / `Model(..., journal=journal)` |

The most specific one wins. A path ending in `.jsonl` opens a line file; any other path
opens SQLite. Both use only the Python standard library.

## What is recorded

Every entry has `id`, `seq`, `at` (UTC), `kind`, and the IDs that tie it to the rest:
`run_id`, `session_id`, and where they apply `model_call_id` and `call_id` (the tool call).

| Kind | When | Main fields |
| --- | --- | --- |
| `run_start`, `input`, `run_end` | an agent run starts, gets a prompt, ends | `prompt`, `role`; `outcome`, and `error`/`detail` on failure |
| `model_request` | before every model call | `provider`, `model`, `operation`, `prompt`, `instructions`, `tools`, `params`, `context_entries` |
| `model_response` | a model call succeeded | `message`, `tool_calls`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `finish_reason`, `latency_ms`, `first_chunk_ms` |
| `model_error` | a model call failed | `error`, `detail`, `partial` (text received before a stream broke), `latency_ms` |
| `model_chunk` | each streamed text piece (only with `chunks=True`) | `text` |
| `approval` | a permission callback decided a call | `call_id`, `name`, `allow`, `reason`, `args` when edited |
| `compaction` | older history was summarized or dropped | `compaction_id`, `outcome`, `summary`, `covered`, `tokens_before`, `tokens_after`, `summarizer`, `error`, `focus` |
| `steer` | steered input was added to the conversation | `prompt`, `role` |
| `retry` | a call is about to be repeated | `attempt`, `error`, `pause` |
| `tool_call` | **before** a tool runs | `call_id`, `name`, `args` |
| `tool_result`, `tool_error` | after it returns, fails or is denied | `result` or `error`, `latency_ms` |
| `handoff`, `final`, `event` | model switched; run ended by a final tool; extension or custom event | `source`/`target`; `name`, `output`; `name`, `args` |
| `session_snapshot` | at the end of every agent run | the whole saved session |
| `mcp_connect`, `mcp_disconnect`, `mcp_tool`, ... | MCP hub activity | `server`, and details |

Because `tool_call` is written before the tool runs, a crash in the middle leaves a
`tool_call` with no result: you can see exactly what was in flight.

Plain `model.invoke()`, `ainvoke()` and `astream()` calls are recorded too, not only
agents. A subagent's entries share the lead's `run_id`, have their own `session_id`, and
carry the `call_id` of the delegating tool call. Labels set with
`bus.scope(stage="draft")` on the diagnostic bus appear on every entry in that block.

## Options

```python
synaptic.persist("runs.db", strict=True, chunks=True, context="full", secrets=[API_KEY])
```

- `payloads` (default `True`): keep prompts, messages, arguments and results. `False`
  keeps only metadata: IDs, names, token counts, timings, outcomes.
- `chunks` (default `False`): also record every streamed text piece. The response entry
  already has the full text, so this mostly adds volume.
- `context` (default `"summary"`): each `model_request` records how many history entries
  the model saw. `"full"` records the entries themselves on every call, which grows
  quickly in long conversations.
- `snapshots` (default `True`): save the session at the end of each agent run.
- `strict` (default `False`): a failed write warns and the run continues. With `True` it
  raises `JournalError` and the run fails, for when a missing record is unacceptable.
- `prices`: a `Prices` table; adds `cost` to every `model_response` and to `usage()`.
- `secrets`: strings blanked out wherever they appear. Fields whose names look like
  credentials (`api_key`, `authorization`, `password`, `token`, ...) are always redacted.
- `redact`: your own function applied to every entry before it is stored.

Nothing is truncated: large tool results and long prompts are stored whole.

## Reading it back

```python
journal.entries(run_id=..., kind=["tool_call", "tool_error"])   # filter by any field
journal.runs(session_id=...)        # one summary per run: outcome, tokens, time, errors
journal.usage(session_id=...)       # totals over any filter
```

## Resuming from the journal

```python
session = journal.session(session_id)     # the last saved state of that session, or None
agent = Agent(model, tools=tools, session=session)
agent.run("carry on")                     # or agent.run(None) to continue without a prompt
```

If the saved run stopped with a tool call whose outcome is unknown, continuing raises
until you reconcile it, as with any restored session. Extensions need the same `Skill`
and `Todos` objects passed again.

## Keeping storage out of the run's way

By default each entry is written before the run continues, which costs a few hundredths
of a millisecond on a local disk. For a slow disk, a network database, or streamed
chunks, write in the background instead:

```python
synaptic.persist("runs.db", buffered=True)

# or, with control over the queue and failures:
from synaptic.journal import Buffered, SQLiteStore
store = Buffered(SQLiteStore("runs.db"), max_pending=10_000, retry_after=5.0, on_error=report)
synaptic.persist(store)
```

- The run never waits: entries are queued and written, in order, on a background thread.
- If the store fails, the entry is kept and tried again after `retry_after` seconds.
  Nothing is lost while the queue has room, and the run is not slowed.
- If more than `max_pending` entries are waiting, new ones are dropped and counted in
  `store.dropped` (`on_full="drop"`, the default), or the caller waits (`"block"`).
- `journal.entries()` and `journal.close()` wait for the queue first; `store.flush()`
  does it on demand. Queued entries are also written when the process exits normally.
- A hard crash can lose entries still in the queue. That is the trade for speed, and it
  is why `strict=True` cannot be combined with a buffered store.

## When the store fails

Recording is never allowed to break a run unless you ask for that:

| Setting | A failed write... |
| --- | --- |
| default | warns and the run continues |
| `on_error=fn` | calls `fn(error, entry)` instead of warning; an error in `fn` is ignored |
| `retry_after=seconds` | also skips writing for that long, counting skipped entries in `journal.dropped`, so a store that fails slowly cannot hold up every step |
| `buffered=True` / `Buffered(...)` | happens off the run's thread; warns once per outage (or calls `on_error`), keeps and retries entries |
| `strict=True` | raises `JournalError` and the run fails |

`journal.failures` counts failed writes. With a buffered store, look at
`journal.store.failures`, `.dropped` and `.pending`.

## Sending runs to your tracing tool (OpenTelemetry)

```python
from synaptic.journal.otel import OpenTelemetryStore

synaptic.persist(OpenTelemetryStore())        # install with: pip install "synaptic[otel]"
```

Each agent run becomes a span with its model calls and tool calls as child spans; a
subagent's run nests under the tool call that started it. Model spans carry the model,
provider, token counts, cost and timings; failures set the span's error status. Retries,
handoffs, pauses and other entries appear as events on the run's span.

It uses whatever tracer provider and exporter your application has configured, so runs
show up beside your other traces. Only text, number and boolean fields become span
attributes, so prompts and messages (text) are attached but tool arguments and
structured results are not. Use `payloads=False` to keep content out of traces
entirely. The store only writes: `journal.entries()` returns nothing, so pair it with a
real store if you also want to read runs back. Wrap it in `Buffered(...)` like any other
store.

## Your own storage

```python
class PostgresStore:
    def append(self, entry: dict) -> None: ...          # write one entry
    def read(self, **filters) -> list[dict]: ...        # matching entries, in written order
    def close(self) -> None: ...

synaptic.persist(PostgresStore(...))
```

Entries are plain JSON-compatible dicts. `MemoryStore`, `JSONLStore` and `SQLiteStore`
are in `synaptic.journal`.

A store may define these three methods with `async def` (for an async database driver).
Wrap it in `Buffered(...)`, or pass `buffered=True`: the background thread runs them,
which also makes it usable from synchronous code.

## Things to know

- Without `buffered`, writes happen in the path of the run. Measured on a local SSD:
  about 0.03 ms per ordinary entry for SQLite and 0.013 ms for a line file, and about
  0.4 ms for a 110 KB tool result. A slow custom store slows the run by its own latency
  unless it is buffered.
- Tool results that are not JSON-compatible are stored as a type tag such as
  `<MyObject>`; a session containing them cannot be fully restored from its snapshot.
- The journal is separate from the `Ledger` (an in-memory record of one agent, used for
  replay and compare) and from the diagnostic log (best-effort, truncating). Use the
  journal when the record must be complete and kept.
- An agent with its own `journal` lends it to its model for the duration of each run and
  hands the model's own setting back afterwards.
