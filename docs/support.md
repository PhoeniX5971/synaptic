# Support and limitations

What Synaptic has been measured on, and the limits you should plan around.

## Measured support

| Check | Environment | Result |
| --- | --- | --- |
| Lint, full-package typing, test suite | CPython 3.11, 3.12, 3.13 and 3.14 on Linux x86_64 | passing |
| Wheel/sdist build, isolated installs for core and every optional extra, installed-consumer typing | CPython 3.13 on Linux x86_64 | passing |

Reproduce with:

```sh
uv sync --frozen --all-extras --python 3.13.8
uv run --frozen --all-extras python scripts/check_quality.py
uv run --frozen --all-extras python scripts/check_release.py
```

The tracked CI workflow has not completed a run on GitHub yet: it failed at startup
until a workflow-file error was corrected, and no run has confirmed the correction. These
results are local only. The workflow also runs macOS and Windows as non-gating jobs;
neither platform has a result yet.

**Dependency versions.** The versions in `uv.lock` are the ones measured: openai 2.54,
anthropic 0.125, google-genai 1.75, google-cloud-aiplatform 1.165, together 2.42,
xai-sdk 1.21, mcp 1.30, pydantic 2.14, httpx 0.29. The extras allow a range below each
SDK's next major version. Newer majors exist for most of them (openai 3, anthropic 1 and
2, google-genai 2 and 3, google-cloud-aiplatform 2, together 3, mcp 2) and are **not
supported yet**: in a trial the provider adapters mostly worked, but the MCP 2 client
API differs and breaks Synaptic's MCP error handling. A project that needs one of those
majors cannot install the matching Synaptic extra today.

Not measured: Windows, macOS, other interpreters, SDK versions outside `uv.lock`, and
live provider services. Provider adapters are verified against the pinned SDK types
and recorded HTTP fixtures; a provider or model may support less than its adapter.
Package version ranges are not a support claim.

## Stability

Introduced together and not yet exercised by production consumers or live providers:
the run ledger and replay, model handoff, subagents, context compilers, task state,
parallel tool dispatch, returned tool errors, and the extension seam with final
answers, todos and skills. They are tested, but treat their
interfaces as subject to change until they have real use. Model, tools, history,
events and the provider adapters are the established core.

## Limitations

**Execution**

- Tool effects are at-most-once. Synaptic never replays a tool; an interrupted call is
  recorded as uncertain and must be reconciled before the conversation continues.
  Exactly-once behaviour depends on your tools being idempotent.
- By default a tool that raises ends the run (after a `tool_error` event). Opt in with
  `tool_errors="return"` to send the error to the model instead; a returned failure may
  still have had partial effects.
- A cancelled thread-scheduled tool may keep running after cancellation is reported.
- Parallel tool dispatch applies to `Agent.arun`/`astream` only. Synchronous tool
  functions overlap only when the executor has a thread scheduler.

**State and storage**

- Synaptic stores nothing. Saving a `Session`, `History` or `Ledger` is your application's job.
- `History(archive_limit=...)` bounds resolved evidence; unresolved exchanges are always kept.
- Context budgets bound the history window, not total request tokens.
- `ResponseMem.latency_ms` and history compilers are not serialized.
- `dedup_tools` is lossy compaction and does not imply stable external state.

**Agent control**

- A context compiler's output is checked only for shape (non-empty, memory objects, complete
  tool exchanges); it can still produce an ordering a provider rejects.
- Model handoff applies at turn boundaries and cannot cross signal modes.
- Each running agent needs its own `Model` instance; a nested run on a shared one is refused.
- Ledger replay really executes tools. It re-sends images/audio given as paths or URLs,
  not in-memory objects.
- A parent's `abort` event reaches subagents, except through thread-scheduled sync tools.

**MCP**

- A tool call that exceeds `request_timeout` is abandoned, not undone: the server may
  still finish it. Check `MCPTimeoutError.dispatched` before retrying anything with
  side effects.
- The hub's `concurrency` (default 4) is shared by all servers and by loading; slow
  tools on one server can make others wait for a slot.
- The tool list is refreshed after a reconnect or a server's change notice, at the end
  of the next call, not instantly.
- Only MCP 1.30 is supported; the 2.x client API is not.

**Providers**

- Vertex correlates tool results by function name; its SDK exposes no call ID.
- `set_ensure_ascii` is process-wide, not per model.
- Resource content references are preserved in history but rejected for provider submission.

**Other**

- MCP discovery and media size limits are checked after reading up to the limit; they
  are not a sandbox against a hostile server.
- Typing: the package is fully type-checked, but dynamic SDK payloads are not strictly typed.
