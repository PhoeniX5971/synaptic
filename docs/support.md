# Support and limitations

What Synaptic has been measured on, and the limits you should plan around.

## Measured support

| Check | Environment | Result |
| --- | --- | --- |
| Lint, full-package typing, test suite | CPython 3.11, 3.12, 3.13 and 3.14 on Linux x86_64 | passing |
| Lint, full-package typing, test suite | CPython 3.13 on macOS 15 (arm64) and Windows Server 2025, in CI | passing |
| Wheel/sdist build, isolated installs for core and every optional extra, installed-consumer typing | CPython 3.13 on Linux x86_64 | passing |

Reproduce with:

```sh
uv sync --frozen --all-extras --python 3.13.8
uv run --frozen --all-extras python scripts/check_quality.py
uv run --frozen --all-extras python scripts/check_release.py
```

The tracked CI workflow runs the same checks on GitHub for every push: Linux on
CPython 3.11, 3.12, 3.13 (with the release check) and 3.14, plus macOS and Windows on
CPython 3.13. All of these pass.

**Dependency versions.** Each extra allows two major versions of its SDK, and both
ends have been measured with the same code:

| SDK | Locked and release-checked | Previous major, quality gate only | Allowed range |
| --- | --- | --- | --- |
| openai (also DeepSeek, Universal OpenAI) | 3.68 | 2.54 | >=2.16,<4 |
| anthropic | 2.20 | 1.17 and 0.125 | >=0.84,<3 |
| google-genai | 2.34 | 1.75 | >=1.61,<3 |
| google-cloud-aiplatform | 2.12 | 1.165 | >=1.71,<3 |
| together | 3.7 | 2.42 | >=2.2,<4 |
| mcp | 2.3 | 1.30 | >=1.30,<3 |
| xai-sdk | 1.21 | — | >=1.8,<2 |

Versions between those points are not measured. google-genai 3 is outside the allowed
range: Google's own Vertex SDK requires google-genai below 3, so the two cannot be
installed together.

Not measured: other interpreters, installs and packaging on macOS and Windows, SDK versions outside `uv.lock`, and
live provider services. Provider adapters are verified against the pinned SDK types
and recorded HTTP fixtures; a provider or model may support less than its adapter.
Package version ranges are not a support claim.

## Stability

Introduced together and not yet exercised by production consumers or live providers:
the run ledger and replay, model handoff, subagents, context compilers, task state,
parallel tool dispatch, returned tool errors, pause and resume, budgets and fallback,
the extension seam with final
answers, todos and skills, and the journal. They are tested, but treat their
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

- Synaptic stores nothing unless you turn on the journal with `synaptic.persist(...)`.
  Entries are unbounded in size; retention, rotation and backups of the store are
  yours. A lenient journal (the default) can miss an entry if a write fails, and a
  buffered one can lose queued entries in a hard crash; use `strict=True` with an
  unbuffered store when neither is acceptable.
- `History(archive_limit=...)` bounds resolved evidence; unresolved exchanges are always kept.
- Context budgets bound the history window, not total request tokens.
- `ResponseMem.latency_ms` and history compilers are not serialized.
- `dedup_tools` is lossy compaction and does not imply stable external state.

**Agent control**

- Pausing needs sequential dispatch to be exact: in a parallel batch the sibling calls
  finish first. A paused subagent's own session stays paused; only its lead is resumed.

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
- Resources and prompts can be listed and read; resource subscriptions and change
  notifications are not handled.
- MCP SDK 1.30 and 2.3 are both supported. With SDK 2, unknown vendor fields on a tool
  result are dropped by the SDK before Synaptic sees them, so `extensions` is empty;
  with SDK 1 they are preserved.

**Providers**

- Claude thinking blocks and Gemini thought signatures are returned to the provider with
  the tool-call turn they came from, as both providers require. This is checked against
  the SDKs' wire format with fixture responses, not against the live services.
- A tool call made by another provider (for example before a handoff or fallback) has no
  Gemini signature; Synaptic sends Google's documented placeholder
  `skip_thought_signature_validator` for it. Google notes this can lower answer quality
  for that turn.
- Gemini signatures on text-only replies are not kept; Google treats returning them as
  optional.
- google-cloud-aiplatform releases that predate thought signatures cannot send them;
  Gemini 3 models with tools on Vertex need a release that has the field.
- With Anthropic SDK 2, `temperature` is not sent to Claude: the SDK no longer accepts it.
- Prompt caching is requested explicitly only for Claude; elsewhere it depends on the
  provider's automatic caching, which Synaptic reports but does not control.

- Vertex correlates tool results by function name; its SDK exposes no call ID.
- `set_ensure_ascii` is process-wide, not per model.
- Resource content references are preserved in history but rejected for provider submission.

**Other**

- MCP discovery and media size limits are checked after reading up to the limit; they
  are not a sandbox against a hostile server.
- Typing: the package is fully type-checked, but dynamic SDK payloads are not strictly typed.
