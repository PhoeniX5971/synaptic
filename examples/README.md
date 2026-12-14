# Examples

## Without credentials

[`offline.py`](offline.py) runs a tool, records its result in a history and restores
that history from JSON. It needs no provider and no network:

```sh
python examples/offline.py
```

## Against a provider

The scripts in [`live/`](live/) call a real model, so they need credentials and can cost
money. Install the extra for your provider, then say which model to use:

```sh
pip install -e ".[openai]"
export SYNAPTIC_PROVIDER=openai          # openai, claude, gemini, vertex, xai, deepseek, together, universal_openai
export SYNAPTIC_MODEL=gpt-4o-mini
export SYNAPTIC_API_KEY=...
export SYNAPTIC_BASE_URL=...             # optional: an OpenAI-compatible server such as vLLM or Ollama

python examples/live/chat.py
```

| Script | Shows |
| --- | --- |
| [`live/chat.py`](live/chat.py) | one model call with token counts, then a streamed reply |
| [`live/agent_tools.py`](live/agent_tools.py) | an agent calling tools until it can answer, with tool events printed |
| [`live/structured.py`](live/structured.py) | a run that ends with a validated Pydantic result |
| [`live/journal.py`](live/journal.py) | recording a run to SQLite and reading back its entries and usage |

The test suite runs each of these against a scripted model
([`tests/test_examples.py`](../tests/test_examples.py)), so they stay in step with the
API. That does not exercise a provider.
