# Core: Agent

`Agent` wraps a `Model` with a multi-turn tool loop.

## Why Use Agent

`Model(autorun=True)` can execute tools for one model response. `Agent` goes
further: after tools run, it calls the model again with the tool results in
history, so the model can produce a final answer.

## Constructor

```python
Agent(
    model,
    session=None,
    max_turns=10,
    permission=None,
    events=None,
    max_parallel_tools=1,
    ledger=None,
    context=None,
)
```

- `max_parallel_tools`: concurrency limit for tools marked parallel-safe (see tool guide).
- `ledger`: a `Ledger` that records every run (see ledger guide).
- `context`: function choosing what each model call sees (see Context below).
- `tool_errors`: `"raise"` (default) or `"return"` (see Tool failures below).
- `budget`: a `Budget` limiting tokens, cost, time or tool calls for each run.
- `fallbacks`: models to continue on if a model call fails.
- `retry`, `journal`: see the retry policy and persistence guides.

- `model`: configured `Model`.
- `session`: `Session` with isolated history and state.
- `max_turns`: maximum model/tool cycles.
- `permission`: callback deciding whether a tool may run.
- `events`: `EventBus` instance.

## Run

```python
agent = Agent(model)
res = agent.run("Use tools if needed")
print(res.message)
```

Async:

```python
res = await agent.arun("Use tools if needed")
```

## Permission Callback

```python
def allow(tool_name: str, args: dict) -> bool:
    return tool_name != "delete_file"

agent = Agent(model, permission=allow)
```

Async permission callbacks are supported by `arun`.

If permission returns `False`, Synaptic records:

```python
{"name": tool_name, "error": "Permission denied"}
```

A callback can return an `Approval` when yes or no is not enough:

```python
from synaptic import Approval

async def review(tool_name, args, call_id):          # call_id is passed if declared
    answer = await ask_person(call_id, tool_name, args)
    if answer.rejected:
        return Approval.deny("Not on the production database")   # the model reads this
    if answer.changed:
        return Approval.edit(answer.args)             # run with these arguments instead
    return True
```

- A denial with a reason is recorded as `"Permission denied: <reason>"`, so the model can
  adjust instead of retrying blindly.
- Edited arguments are validated like the model's own. If they are invalid the tool does
  not run and the model is told the edit was rejected. The model's original call stays
  in history as it was made; only the execution uses the edit.
- `approval_requested(call)` fires before the callback and `approval_resolved(call,
  approval)` after it, so an interface can show and clear a prompt.
- "Always allow" rules and other scopes belong in your callback, not in Synaptic.

## Sessions

```python
from synaptic import Session

session = Session(metadata={"user_id": "u_123"})
agent = Agent(model, session=session)
```

The agent sets `session.state` to `running` during work and to `done`, `failed`,
`cancelled` or `exhausted` afterward. A finished session accepts a follow-up run directly, so one `Session` can carry a whole
conversation; only a session that is currently `running` refuses a new run.
`session.reset()` still exists and simply marks a finished session idle.

## Events

```python
agent.on("tool_start", lambda call: print(call.name))
agent.on("tool_end", lambda call, result: print(result, result["latency_ms"]))
agent.on("step_end", lambda response: print(response.message))
```

`arun` and `astream` also emit `text_delta`; a raising tool emits `tool_error`.

## Streaming

`Agent.astream()` runs the full multi-turn loop and yields chunks as they arrive,
across model turns and tool calls. `arun()` is the same run without consuming chunks
yourself: it returns the final response.

## Task State

`agent.task` (the same dict as `session.task`) holds facts about the work that should
not depend on the conversation: goals, completed steps, IDs. Tools update it through a
closure or bound method; it is saved with the session.

```python
@autotool("Mark a step complete")
def complete(step: str) -> str:
    agent.task.setdefault("done", []).append(step)
    return "recorded"
```

Keep values JSON-compatible. Do not confuse it with `session.state`, which is the run
lifecycle (`idle`, `running`, `done`, ...).

## Context

By default each model call sees the history window. Pass `context` to decide instead:

```python
def compile_context(entries, task):
    brief = UserMem(f"Goal: {task['goal']}. Done: {task.get('done', [])}", None)
    return [brief, *entries[-6:]]

agent = Agent(model, context=compile_context)
```

The function runs for every provider request and returns the memories to send. The
stored history is never changed, so nothing is lost. Keep it fast and free of side
effects. A `ResponseMem` holds its tool calls and results together, so dropping or
keeping whole entries never splits a tool exchange; ordering and a valid first message
for your provider are your responsibility. `history.compiler = fn` does the same for a
bare `Model`.

## Saving and resuming

```python
saved = json.dumps(agent.session.to_dict())
...
session = Session.from_dict(json.loads(saved))
Agent(model, tools=tools, session=session).run(None)   # continue without a new prompt
```

`run(None)` continues from the stored history. If the saved run stopped with a tool
call whose outcome is unknown, continuing raises until you reconcile it with
`complete_tool_call`. Where the saved session is stored is up to you.

## Steering

```python
run = asyncio.create_task(agent.arun("Draft the report"))
...
agent.steer("Use metric units throughout")   # from another task, thread or event handler
```

`agent.steer(message)` gives a running agent more input without stopping it. The message
(a string, or a `UserMem`; `role=`, `images=` and `audio=` are accepted) is added to the
conversation at the next turn boundary, before the next model call. A model response or
tool batch in progress always finishes first. If the model was already giving its final
answer, the run continues with one more turn so the input is not ignored.

- A `steer_applied` event reports how many messages were added.
- Steering an agent with no run in progress raises `NotRunning`; pass the message to
  `run()` instead.
- Input the run never reached (it failed, was cancelled, ran out of turns, or a tool
  ended it) stays in `session.pending`, is saved with the session, and is added ahead of
  the prompt of the next run.

## Handoff

```python
agent.on("tool_end", lambda call, result: agent.handoff(stronger_model))
```

`agent.handoff(model)` moves the run to another model at the next turn boundary: same
session, history, tools and task, no new user prompt, and a stream being consumed simply
continues. The response in progress finishes on the current model. The target keeps its
own instructions, or inherits the agent's if it has none. It must not be in use
elsewhere and must use the same signal mode.

## Subagents

```python
researcher = Agent(research_model, tools=[search])
lead = Agent(model, tools=[researcher.as_tool("research", "Research a topic in depth")])
```

The delegate runs its own loop with its own session and turn budget and returns its
final message as the tool result, or its structured result if it ended through a
final-answer tool. If the delegate runs out of turns, the lead sees an ordinary tool
failure; the lead's own budget is not reported as exhausted. A reused delegate keeps
its session state between delegations, including todo items already marked done. Cancelling the lead cancels the delegate. Give the
delegate its own `Model` instance. Reusing one agent keeps its memory between
delegations and runs them one at a time; pass a factory for fresh, parallel delegates:

```python
from synaptic import subagent
tool = subagent("research", "Research a topic", lambda: Agent(make_model(), tools=[search]))
```

Use `sync=True` when the lead runs with `Agent.run`.

## Run modes

`run` is fully synchronous and makes ordinary non-streaming model calls. `astream`
streams. `arun` is `astream` drained for you: it returns the final response, and
`text_delta` handlers and signals fire exactly as they do when streaming. All three
follow one loop, so turn budgets, handoff, context and tool behaviour are identical.

## Tool failures

By default an exception in a tool ends the run; `tool_error` handlers are told first.
To let the model see the failure and decide what to do next:

```python
agent = Agent(model, tools=tools, tool_errors="return")

@autotool("Charge a card", errors="raise")      # per-tool override, either direction
def charge(amount: int) -> str: ...
```

A returned failure becomes the tool result `{"error": "LookupError: not found"}` in the
provider's native error form, is journaled as `failed`, and fires `tool_end` like any
other result. The exception text is sent to the model, so keep secrets out of tool
errors. Returning does not mean nothing happened: the tool may have acted before failing.

## Retrying model calls

`Agent(model, retry=RetryPolicy(...))` repeats a model call that failed before
producing any output. See [retry policy](../retry-policy.md).

## Budgets

`max_turns` limits how many times the model is called. A `Budget` limits what a run
actually uses:

```python
from synaptic import Budget, BudgetExceeded

agent = Agent(model, tools=tools, budget=Budget(max_tokens=200_000, max_cost=0.50,
                                                max_seconds=120, max_tool_calls=40, prices=prices))
try:
    agent.run("...")
except BudgetExceeded as error:
    print(error, agent.spent)
```

Limits are checked before each model call and after each batch of tool calls. The step
in progress always finishes, so a run can go over by one step; it is never cut off
mid-call. `agent.spent` holds the current run's totals whether or not a budget is set:
model and tool calls, input, output and cached tokens, seconds, and cost when prices are
known (from the budget or the journal).

## Fallback models

```python
agent = Agent(primary, tools=tools, fallbacks=[backup, last_resort],
              retry=RetryPolicy(retries=2))
```

If a model call fails before producing any output, and retries (if configured) are used
up, the run moves to the next fallback model and repeats that call. Session, history,
tools and task carry over, exactly as with `handoff`. A `fallback` event
(`source, target`) fires and the ledger and journal record it.

- A failure after output has started is not retried or moved: output is never replayed.
- `ValueError` and `TypeError` do not trigger a fallback; they mean the request itself
  is wrong, and another model would fail the same way.
- Every run starts on the primary model again, so one failed call per run is the cost of
  a long outage. Use `agent.handoff(model)` to move for good.

## Waiting for a person

A tool or a permission check can stop the run until someone answers, then the run
continues exactly where it stopped. The answer can come seconds or days later, from the
same process or another.

```python
from synaptic import Pause

def permission(name, args):
    if name == "send_payment":
        raise Pause("Approve this payment?", amount=args["amount"])
    return True

agent = Agent(model, tools=tools, permission=permission)
res = agent.run("Pay the invoice")
if res.paused:                       # {"call_id", "name", "prompt", "data"}
    show_to_reviewer(res.paused)
    ...
    res = agent.resume(approve=True)         # run the tool now
    # or agent.resume("over the limit", approve=False)   # refuse; the model is told why
```

A tool can also ask for input itself; the answer becomes that tool's result:

```python
def ask_user(question: str) -> str:
    raise Pause(question)

res = agent.run("Book the trip")
res = agent.resume("Window seat, please")    # returned to the model as ask_user's result
```

- A paused run ends cleanly with `session.outcome == "paused"`. Tool calls that already
  finished keep their results; calls of the same response that had not started run when
  you resume.
- While a session is paused, nothing else can run on it until it is resumed.
- Use `aresume` for async agents and `astream_resume` to stream the continuation. With
  `astream`, a pause arrives as a final chunk whose `extensions["paused"]` holds the
  details. A `paused` event fires as well.
- To resume in another process, save the session (`session.to_dict()` or the journal),
  restore it, build the agent with the same tools and call `resume`:

  ```python
  session = journal.session(session_id)
  Agent(model, tools=tools, session=session).resume(approve=True)
  ```
- `approve=True` on a pause raised by a tool runs that tool again; answer those with a
  value instead. If a subagent pauses, its lead pauses, and the answer goes to the lead.
