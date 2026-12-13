# Quickstart

This guide builds a small Synaptic app with a model, a tool, memory, and an
agent. Install Python 3.11+ and `pip install -e ".[openai]"` first.
See [runtime contracts](contracts.md) for cleanup, cancellation and policy.

## 1. Create A Model

```python
from synaptic import Model, Provider

model = Model(
    provider=Provider.OPENAI,
    model="gpt-4o-mini",
    api_key="...",
    instructions="Be direct and useful.",
)

res = model.invoke("Say hello in one sentence")
print(res.message)
```

`Provider` selects the adapter. `model` is the provider's model id.

## 2. Add A Tool

```python
from synaptic import autotool

@autotool("Add two integers")
def add(a: int, b: int) -> int:
    return a + b
```

Pass the tool to `Model`:

```python
model = Model(
    provider=Provider.OPENAI,
    model="gpt-4o-mini",
    api_key="...",
    tools=[add],
    autorun=True,
)

res = model.invoke("Use a tool to add 7 and 8")
print(res.tool_results)
```

`autorun=True` executes returned tool calls for that one model turn.

## 3. Use An Agent

```python
from synaptic import Agent

agent = Agent(model, tools=[add], max_turns=5)
res = agent.run("Add 7 and 8, then explain the answer")
print(res.message)
```

`Agent` continues after tools run, so the final answer can use tool results.

## 4. Stream Text

```python
async for chunk in model.astream("Write a short poem"):
    if not chunk.is_final:
        print(chunk.text, end="")
```

Each chunk is a `ResponseChunk` with `text`, `is_final`, optional
`function_call`, and optional token metadata.

## 5. Keep Sessions Separate

```python
from synaptic import Session, ToolRegistry

registry = ToolRegistry()
session = Session()
model = Model(
    provider=Provider.OPENAI,
    model="gpt-4o-mini",
    api_key="...",
    tool_registry=registry,
)
agent = Agent(model, session=session, tool_registry=registry)
```

Use one `Session` per conversation and one `ToolRegistry` when tool scope must
be isolated.

## 6. Where next

- [Agent guide](core/agent.md): task state, context, saving and resuming, handoff,
  subagents, and sending tool failures back to the model.
- [Extensions](core/extensions.md): final answers, todo lists and skills.
- [Tool guide](core/tool.md): parallel-safe tools and non-English text.
- [Events](core/streaming-events.md) and the [run ledger](core/ledger.md): observing,
  timing and recording runs.
- [Persistence](core/persistence.md): record everything a run does and resume from it.
- [Compaction](core/compaction.md): keep long conversations inside the context window.
- [Support and limitations](support.md) before you rely on it in production.
