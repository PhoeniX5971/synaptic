# Core: Model

`Model` is the provider-neutral interface for a single LLM configuration.

## Constructor

```python
Model(
    provider,
    model,
    temperature=0.8,
    api_key="",
    max_tokens=1024,
    tools=None,
    history=None,
    autorun=False,
    automem=False,
    blacklist=None,
    location=None,
    project=None,
    instructions="",
    response_format=ResponseFormat.NONE,
    response_schema=None,
    base_url=None,
    tool_registry=None,
)
```

## Important Options

- `provider`: a `Provider` enum value.
- `model`: provider model id.
- `tools`: tools bound only to this model.
- `tool_registry`: scoped registry used by the adapter.
- `history`: `History` object used as provider context.
- `autorun`: execute tool calls after a model response.
- `automem`: write user and assistant turns to history.
- `instructions`: system or developer guidance sent to the provider.
- `response_format`: `ResponseFormat.NONE` or `ResponseFormat.JSON`.
- `response_schema`: schema used for structured JSON responses.
- `prompt_cache`: `True` or a cache key string; see Prompt caching below.
- `enforce_schema`: for OpenAI-compatible providers, send the schema as `json_schema`
  (`True`) or request only a JSON object (`False`). Default depends on the provider.
- `blacklist`: tool names that must not be executed.
- `location` / `project`: Vertex provider configuration.
- `base_url`: Universal OpenAI-compatible endpoint.

## Invocation

```python
res = model.invoke("Hello")
print(res.message)
```

`invoke` runs one synchronous, non-streaming call. `ainvoke` returns the same kind of
response but is awaitable; internally it is `astream` consumed to the end. Responses
carry `latency_ms`, the duration of the model call.

```python
res = await model.ainvoke("Hello")
```

## Token counts

Every response, streamed or not, carries the same three counts, with the same meaning
for every provider:

- `input_tokens`: every token sent, whether or not it came from the provider's cache.
- `cached_tokens`: the part of `input_tokens` read from the provider's prompt cache
  (billed at a reduced rate), or `None` when not reported.
- `cache_write_tokens`: the part written to the cache on this call (Anthropic only).
- `output_tokens`: every token generated and billed as output, **reasoning included**.
- `reasoning_tokens`: the part of `output_tokens` spent reasoning, or `None` when the
  provider does not report it separately.

```python
res = model.invoke("Hello")
print(res.input_tokens, res.output_tokens, res.reasoning_tokens, res.cached_tokens)
```

Synaptic asks for usage on every stream (`stream_options.include_usage` for
OpenAI-compatible providers; through `extra_body` for Together, whose SDK has no such
argument), so streamed replies get counts too. Pass your own `stream_options` (or, for
Together, `extra_body={"stream_options": ...}`) to change that; your values win.

| Provider | Reasoning count | How `output_tokens` is formed |
| --- | --- | --- |
| OpenAI, DeepSeek, Universal OpenAI, Together | `completion_tokens_details.reasoning_tokens` | `completion_tokens` (already includes reasoning) |
| Gemini | `thoughts_token_count` | candidates plus thoughts |
| xAI | `reasoning_tokens` | completion plus reasoning, when the response total shows they were counted separately |
| Claude, Vertex | not reported (`None`) | as reported |

The counts are saved with the reply in history; `reasoning_tokens` is written only when
known.

## Reasoning text

When a provider returns the model's reasoning (also called thinking), Synaptic keeps it
apart from the answer:

```python
res = model.invoke("Which option is safer?", thinking={"type": "enabled", "budget_tokens": 2000})
print(res.reasoning)   # the model's reasoning text
print(res.message)     # the answer only

async for chunk in model.astream("..."):
    if chunk.reasoning:
        show_thinking(chunk.reasoning)
```

On an agent, subscribe with `agent.on("reasoning_delta", fn)`. Reasoning is stored with
the reply and in the journal. The readable text is never sent back as context; what a
provider requires back for tool use (Claude's signed thinking blocks, Gemini's thought
signatures) is kept alongside the reply and returned automatically.

| Provider | Read from |
| --- | --- |
| OpenAI-compatible (OpenAI, DeepSeek, Universal OpenAI, Together) | `reasoning_content` or `reasoning` on the message and stream deltas |
| Claude | `thinking` blocks and `thinking_delta` events |
| Gemini | parts marked `thought` (previously these were mixed into the answer text) |
| xAI | `reasoning_content` |
| Vertex | parts marked `thought` |

Whether a model produces reasoning at all, and how to switch it on, is provider-specific;
pass the provider's own option through as a keyword argument.

## Prompt caching

Providers charge much less for input they have seen before. Synaptic reports cache use
for every provider and requests caching where a provider needs to be asked:

```python
model = Model(Provider.CLAUDE, "claude-...", api_key=..., prompt_cache=True)
model = Model(Provider.OPENAI, "gpt-...", api_key=..., prompt_cache=f"tenant-{tenant_id}")
```

`prompt_cache=True` asks for caching; a string does the same and is also used as the
provider's cache-affinity key where one exists, which keeps related requests on the
same cache.

| Provider | Without the option | With `prompt_cache` | Cached tokens read from |
| --- | --- | --- | --- |
| Claude | **no caching** | cache points after the tools, the system prompt and the last message | `cache_read_input_tokens`, `cache_creation_input_tokens` |
| OpenAI | automatic | a string is sent as `prompt_cache_key` | `prompt_tokens_details.cached_tokens` |
| DeepSeek, Universal OpenAI, Together | automatic where the service supports it | no change | `prompt_tokens_details.cached_tokens` or `prompt_cache_hit_tokens` |
| Gemini, Vertex | automatic (implicit caching) | no change | `cached_content_token_count` |
| xAI | automatic | a string is sent as the conversation ID | `cached_prompt_text_tokens` |

Caches match on an identical prefix, so keep the start of the request stable: Synaptic
sends tools in a fixed order, appends loaded skills at the end of the instructions, and
by default shows the todo list as a trailing message for this reason. Anthropic counts
cache reads and writes outside its own input figure; Synaptic adds them back so
`input_tokens` means the same thing everywhere.

## Cost

Synaptic turns token counts into money with a price table you supply (prices change too
often to ship with the library). Rates are per million tokens:

```python
from synaptic import Price, Prices

prices = Prices({
    "gpt-4o-mini": Price(input=0.15, output=0.60, cached_input=0.075),
    "claude-sonnet": Price(input=3.0, output=15.0, cached_input=0.30, cache_write=3.75),
})
prices.cost("gpt-4o-mini", response)        # cost of one response, or None if unpriced
prices.total(ledger.of("model"))            # cost of a recorded run
```

A model name matches the longest table key it starts with, so dated model versions use
their family's price. Cached and cache-write rates default to the input rate. Reasoning
tokens are part of `output_tokens` and are charged at the output rate.

Pass the table to `Journal(prices=...)` to store `cost` on every model response and get
it in `journal.usage()`, or to a `Budget` to cap what a run may spend.

## Streaming

```python
async for chunk in model.astream("Tell me a story"):
    if not chunk.is_final:          # the final chunk repeats the whole text
        print(chunk.text, end="")
```

Pass an `asyncio.Event` as `abort=` to stop a stream.

## Memory

When `automem=True`, Synaptic stores the user prompt and assistant response:

```python
from synaptic import History

history = History(size=20)
model = Model(..., history=history, automem=True)
model.invoke("Remember this")
```

`model.history = new_history` also updates the underlying provider adapter.

## Tools

`autorun=True` runs tools for one response:

```python
model = Model(..., tools=[tool], autorun=True)
res = model.invoke("Use the tool")
print(res.tool_results)
```

For multi-turn tool use, prefer `Agent`.

## Continuation

Adapters accept `prompt=None`. Agents use this after tool results so the next
provider call continues from history without adding a fake user message.

Autorun stops on execution failure; earlier call-ID receipts remain in the response.
Inspect `model.last_response` after an exception, including with `automem=False`. With
automem enabled the same partial response is retained in history. Pass `abort` to sync,
async or streaming calls to recheck cancellation before each newly admitted effect.
Incomplete responses require explicit reconciliation before provider continuation.
See [runtime contracts](../contracts.md) for outcomes and custom executor admission.
