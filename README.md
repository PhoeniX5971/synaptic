# Synaptic

[![Qualification](https://github.com/PhoeniX5971/synaptic/actions/workflows/qualification.yml/badge.svg)](https://github.com/PhoeniX5971/synaptic/actions/workflows/qualification.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)

**[Documentation](https://synaptic-wiki.vercel.app)** · [Guides](https://synaptic-wiki.vercel.app/docs/intro) · [API reference](https://synaptic-wiki.vercel.app/api/intro)

A Python framework for building LLM agents: one API across providers, a tool loop you
can watch, steer and stop, and an optional complete record of every run.

The core depends on two packages (`pydantic`, `jsonschema`). Provider SDKs, MCP and
OpenTelemetry are extras you install only when you use them.

```python
from synaptic import Agent, Model, Provider, autotool

@autotool("Look up the weather in a city")
def weather(city: str) -> str:
    return f"18°C and clear in {city}"

model = Model(Provider.CLAUDE, "claude-sonnet-5-5", api_key="...")
agent = Agent(model, tools=[weather])

print(agent.run("Should I take a coat to Lisbon?").message)
```

Change `Provider.CLAUDE` to `OPENAI`, `GEMINI`, `VERTEX`, `XAI`, `DEEPSEEK`, `TOGETHER`
or `UNIVERSAL_OPENAI` (any OpenAI-compatible server, such as vLLM or Ollama) and the rest
of the code stays the same.

## Install

```bash
pip install "synaptic[openai] @ git+https://github.com/PhoeniX5971/synaptic.git"
```

Extras: `openai`, `deepseek`, `claude`, `gemini`, `vertex`, `together`, `xai`, `mcp`,
`otel`, or `all`. Python 3.11 or newer. Pass credentials with `api_key=`; Synaptic never
loads `.env` files.

## What you get

**One model API**

- `invoke`, `ainvoke` and `astream` behave the same on every provider, with uniform
  token counts (input, output, reasoning, cached), reasoning text and prompt caching.
- Structured output from a Pydantic class or JSON schema.
- Tools from plain functions with `@autotool`; the schema comes from the type hints.

**An agent loop you control**

- [Steer](docs/core/agent.md#steering) a running agent with new input, without stopping it.
- [Approvals](docs/core/agent.md#permission-callback): allow, deny with a reason the
  model reads, or run the call with edited arguments.
- [Pause for a person](docs/core/agent.md#waiting-for-a-person) and resume later, in the
  same process or another one.
- [Budgets](docs/core/agent.md#budgets) for tokens, cost, time and tool calls;
  [fallback models](docs/core/agent.md#fallback-models) and retries when a call fails.
- [Subagents](docs/core/agent.md#subagents), model handoff mid-run, and parallel
  dispatch for tools marked safe.
- [Events](docs/core/streaming-events.md) for text, reasoning, tool start, progress and
  end, with timings.

**Long-running work**

- [Compaction](docs/core/compaction.md) summarizes older history so a conversation stays
  inside the context window, without splitting a tool call from its result.
- [Todos](docs/core/extensions.md#todo-lists) the run cannot finish without,
  [skills](docs/core/extensions.md#skills) that load instructions and tools on demand,
  and [final answers](docs/core/extensions.md#final-answers) validated against a schema.
- Sessions serialize to JSON and resume, including a run interrupted mid-tool.

**A record of everything**

- [Persistence](docs/core/persistence.md) is one line, and off until you add it: every
  model request, response, error, retry, tool call, token count and timing, to SQLite,
  JSON lines or your own store.
- Export the same data as [OpenTelemetry](docs/core/persistence.md#sending-runs-to-your-tracing-tool-opentelemetry) spans.
- The [ledger](docs/core/ledger.md) can fork, replay and compare runs.

**MCP**

- [`MCPHub`](docs/core/mcp.md) connects stdio and HTTP servers, exposes their tools,
  resources and prompts, reconnects after failures, and can add or remove servers while
  agents are using it.

## A few examples

Stream an agent and watch its tools:

```python
agent.on("tool_start", lambda call: print("calling", call.name, call.args))

async for chunk in agent.astream("Compare the weather in Lisbon and Oslo"):
    if not chunk.is_final:          # the final chunk repeats the whole text
        print(chunk.text, end="")
```

End a run with a typed result:

```python
from pydantic import BaseModel
from synaptic import FinalAnswer

class Report(BaseModel):
    title: str
    score: int

agent = Agent(model, extensions=[FinalAnswer(Report, required=True)])
report = agent.run("Review the document").output      # a Report
```

Put a person in the loop:

```python
from synaptic import Approval

def review(tool_name, args):
    if tool_name == "delete_file":
        return Approval.deny("Deleting files is not allowed here")
    return True

agent = Agent(model, tools=tools, permission=review)
```

Record every run and read back what it cost:

```python
import synaptic

journal = synaptic.persist("runs.db")
agent.run("Summarise the open tickets")
print(journal.usage())      # calls, tokens, cost, time, errors, retries
```

More in [`examples/`](examples/): one that runs with no credentials, and four that run
against a provider of your choice.

## Documentation

The full documentation, with guides, an API reference and search, is at
**[synaptic-wiki.vercel.app](https://synaptic-wiki.vercel.app)**. The same material is
in this repository:

- [Quickstart](docs/quickstart.md) and [overview](docs/Overview.md)
- Guides: [models](docs/core/model.md), [tools](docs/core/tool.md),
  [agents](docs/core/agent.md), [memory](docs/core/memory.md),
  [streaming and events](docs/core/streaming-events.md),
  [extensions](docs/core/extensions.md), [persistence](docs/core/persistence.md),
  [compaction](docs/core/compaction.md), [MCP](docs/core/mcp.md),
  [ledger](docs/core/ledger.md), [flows](docs/core/flows.md)
- [Providers](docs/providers/index.md) and the [provider matrix](docs/provider-matrix.md)
- [Runtime contracts](docs/contracts.md): the exact behaviour of execution, events,
  history and providers

## Status

Synaptic is pre-1.0 (version 0.1.0) and its interfaces can still change; see the
[changelog](CHANGELOG.md) and [migration notes](docs/migration.md).

Every push runs lint, full-package type checking and the test suite on Linux (CPython
3.11 to 3.14), macOS and Windows. Each provider extra accepts two major versions of its
SDK, and both have been measured with the same code. The tests use recorded and scripted
provider responses; runs against the live provider services have not been measured yet,
so read [support and limitations](docs/support.md) before relying on it in production.

## Contributing

See [CONTRIBUTING](CONTRIBUTING.md) and [security reporting](SECURITY.md).

## License

[GNU General Public License v3.0](LICENSE).
