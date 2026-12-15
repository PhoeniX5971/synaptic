# Core: Flow And Pipeline

`Flow` and `Pipeline` are deterministic workflow helpers. They are useful when
your app needs fixed steps instead of an agent deciding what to do next.

## Flow

`Flow` routes between named nodes.

```python
from synaptic.run import Flow, NodeResult

flow = Flow()

@flow.node("draft")
def draft(topic):
    res = writer.invoke(f"Draft about {topic}")
    return NodeResult(output=res.message, next="review")

@flow.node("review")
def review(text):
    res = reviewer.invoke(text)
    return res.message

flow.entry("draft")
final = flow.run("Synaptic")
```

Use `await flow.arun(...)` when nodes are async.

## Pipeline

`Pipeline` runs steps in order.

```python
from synaptic.run import Pipeline

pipeline = Pipeline([
    lambda x: x.strip(),
    lambda x: x.upper(),
])

print(pipeline.run(" hello "))
```

Use `await pipeline.arun(...)` for async steps.

## Agents as stages

A step or node can be an `Agent`. It is asked the previous stage's output and passes on
its own: the validated object when it ended through a [final answer](extensions.md#final-answers),
otherwise its message. Text is passed as it is; anything else reaches an agent as JSON.

```python
from synaptic.run import Pipeline

pipeline = Pipeline([
    ("research", researcher),          # Agent(..., extensions=[FinalAnswer(Notes)])
    ("check", lambda notes: notes if notes.points else fail()),   # plain steps still work
    ("write", writer),
])

async for chunk in pipeline.astream("Solid-state batteries"):
    if not chunk.is_final:                         # is_final marks the end of one stage
        show(chunk.extensions["stage"], chunk.text)
print(pipeline.result)
```

- `astream` yields every agent stage's chunks, each tagged with `extensions["stage"]`.
  `arun` is the same run without the chunks and returns the last output; `run` does it
  in the calling thread.
- A stage is named by a `(name, step)` pair, otherwise `step_1`, `step_2`, ...
  `start="write"` begins at that stage with the value you pass.
- `pipeline.on("stage_start", lambda name, value: ...)` and `stage_end` report progress.
  Each agent's own events (`tool_start`, `tool_progress`, ...) still fire on that agent.
- With the [journal](persistence.md) on, every stage shares one `run_id`, every entry
  carries `stage`, and `stage_start` / `stage_end` entries record what went in and out.
- `abort=event` is passed to the running agent and checked before each stage.
- Give each agent its own `Model`, and run one pipeline object at a time.

In a `Flow`, register an agent with the node that follows it, since an agent cannot
return a `NodeResult`. `next` may be a name or a function of the output:

```python
flow.add("draft", drafter, next=lambda text: "fix" if "TODO" in text else "publish")
flow.add("fix", fixer, next="publish")
flow.add("publish", publisher)
flow.entry("draft")
```

### Shared context

Besides the output handed from one stage to the next, every run has one shared context
that any stage can read and change. Pass your own dict or object with `context=`;
without one, each run gets an empty dict.

```python
from synaptic.run import Flow

def count(state, context):                     # a second parameter receives the context
    context["rounds"] = context.get("rounds", 0) + 1
    return state

flow = Flow()
flow.add("research", researcher, save="notes", next="write")
flow.add("write", writer, next="count",
         prompt=lambda state, context: f"{context['question']}\n\nNotes:\n{context['notes']}")
flow.add("count", count, next=lambda state, context: None if context["rounds"] >= 3 else "write")
flow.entry("research")

context = {"question": "What changed in solid-state batteries?"}
article = await flow.arun(context["question"], context=context)
print(context["notes"], context["rounds"])
```

- A plain step with a second parameter gets the context; one-parameter steps are
  unchanged. A `next` function may take it as a second parameter too.
- `save="notes"` stores the stage's output under that key (an attribute, when the
  context is an object). `prompt=` builds what the stage is asked from the state and the
  context, instead of the previous output.
- In a `Pipeline`, wrap the step: `("research", Stage(researcher, save="notes"))`, with
  `Stage` from `synaptic.run`.
- The context belongs to the run, not to the flow. A paused run keeps it until
  `resume`; after a restart, pass `context=` to `resume` yourself.
- With the journal on, each `stage_end` entry records the context when it is
  JSON-serialisable.
- An agent's tools do not see the context; only steps, `prompt` and `next` do.

### Waiting for a person

When a stage's agent [pauses](agent.md#waiting-for-a-person), the pipeline stops there:
the run returns `None` and `pipeline.paused` holds the stage and the waiting call.

```python
result = await pipeline.arun("Draft the announcement")
if pipeline.paused:                        # {"stage", "call_id", "name", "prompt", "data"}
    answer = await ask_person(pipeline.paused)
    result = await pipeline.aresume(answer)        # or approve=True / approve=False
```

`resume`, `aresume` and `astream_resume` continue that agent and then run the remaining
stages. After a restart, restore the agent's session, build the pipeline again and name
the stage: `pipeline.resume(answer, stage="review")`.

## When To Use These

- Use `Agent` for model-directed tool loops.
- Use `Flow` for branching app logic.
- Use `Pipeline` for simple ordered transformations.
