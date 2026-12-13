# Compaction

A long conversation eventually outgrows the model's context window. Compaction replaces
the older part of the history with one structured summary and keeps the newest part word
for word, so the work continues with what matters still in view.

It is opt-in. Nothing is summarized unless you add it.

## With an agent

```python
from synaptic import Agent, Compaction, CompactionPolicy, History, Model, Provider, Session

summarizer = Model(Provider.CLAUDE, "claude-haiku-5-5", api_key=key)   # its own Model
policy = CompactionPolicy(context_window=200_000)

agent = Agent(
    model,
    session=Session(history=History(size=100_000)),
    extensions=[Compaction(summarizer, policy)],
)
```

- The check runs at every turn boundary, before the model call. A model response or tool
  batch in progress is never interrupted.
- The summarizer must not be the agent's own `Model` object: that one is busy with the
  run. A second `Model` for the same provider and model name is fine; a cheaper one is
  usually enough.
- `History` keeps only its newest `size` entries (10 by default) and drops the rest
  before compaction ever sees them. Give it a large `size` when you use compaction.

## What it does

1. **Trigger.** Compaction is due at 75% of `context_window` after an 8,000-token reply
   reserve (`trigger_fraction`, `reply_reserve`), or at `trigger_tokens` if you set it.
   The window defaults to 128,000 when you do not say.
2. **Cut.** The newest `keep_tokens` (20,000) stay untouched, and always the newest
   entry. The cut prefers a user turn. A tool call is never separated from its result,
   a response still waiting for a result or a person is never summarized, and the
   reasoning state Claude and Gemini need stays on the kept turns.
3. **Summary.** The older part is rendered as a transcript (each tool result clipped to
   `result_clip_tokens`) and summarized under headings: goals, decisions, facts,
   preferences, work done, tool results, open tasks, current state. A span too large for
   one call is summarized in chunks, each folding in the one before.
4. **Placement.** The summary becomes the first entry of the history, followed by the
   kept part. It stays byte for byte the same until the next compaction, so a provider's
   prompt cache keeps hitting. The next compaction folds it into a new single summary.

Instructions (the system prompt) are never part of the history and are never summarized.

## Sizes and counting

Sizes are in tokens. The context size is taken from the provider's own count on the most
recent response, plus an estimate (about four characters per token) for what was added
since. Pass `count_tokens=` to use your own counter for the estimate.

| Option | Default | Meaning |
| --- | --- | --- |
| `context_window` | 128,000 | the model's window |
| `trigger_fraction`, `reply_reserve` | 0.75, 8,000 | when compaction is due |
| `trigger_tokens` | none | an explicit trigger, replacing the two above |
| `keep_tokens` | 20,000 | newest history kept word for word |
| `summary_max_tokens` | 12,000 | upper bound on the summary |
| `result_clip_tokens` | 4,000 | per tool result, in the summarizer's transcript |
| `chunk_tokens` | half the window | summarizer input per call |
| `min_gain_tokens` | a tenth of the trigger | growth required before compacting again |

## When summarizing fails

Compaction never fails a run. If the summarizer raises or returns nothing, the older part
is dropped instead (`record.kind == "truncated"`, `record.error` set), an earlier summary
is kept as it was, and the run goes on. If a history is still over the trigger after
compacting (for example one enormous kept entry), compaction waits until the history has
grown by `min_gain_tokens` before trying again, instead of repeating every turn.

## Events and records

```python
agent.on("compaction_start", lambda info: ...)     # history_tokens, trigger_tokens, manual
agent.on("compaction_end", lambda record: ...)     # summarized
agent.on("compaction_failed", lambda record: ...)  # fell back to truncation

Compaction(summarizer, policy, on_record=store.save_compaction)
```

A `CompactionRecord` has `id`, `kind`, `summary`, `covered` (how many entries),
`tokens_before`, `tokens_after`, `model`, `error`, `focus` and `removed`: the original
entries. Synaptic does not keep the originals once they leave the history; `on_record`
is where you store them if you want the full transcript. The journal and ledger get a
`compaction` entry without the originals.

## Manual compaction

```python
extension.request(focus="the database migration")   # during a run: at the next boundary
await extension.acompact(focus="open questions")    # between runs
```

`focus` tells the summarizer what to pay particular attention to.

## Without an agent

```python
from synaptic import Compactor

compactor = Compactor(summarizer, policy)
record = compactor.compact(model.history)            # or: await compactor.acompact(...)
```

`compact` returns `None` when the history is under the trigger or there is nothing old
enough to summarize; pass `force=True` to compact regardless of size.

## Customizing

- **Your own summarizer.** Anything with `summarize(transcript, previous, *, max_tokens,
  focus)`, or a function with that signature, sync or async. `previous` is the earlier
  summary to fold in.
- **The prompt.** `Compaction(..., prompt=...)` replaces the built-in instructions
  (`synaptic.compaction.PROMPT`) when the summarizer is a `Model`.
- **How the summary is stored.** `format=SummaryFormat(role=..., prefix=..., open=...,
  close=...)`. The default is a user message with a one-line prefix and
  `<summary>` tags. The prefix is how the summary is recognised later, so keep it
  distinctive and do not change it for a history that already has a summary.
