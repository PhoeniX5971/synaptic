"""Cost from a price table, per-run budgets, and automatic fallback to another model."""

import asyncio
import time

import pytest

from synaptic import Agent, Budget, BudgetExceeded, Journal, Ledger, Model, Price, Prices, Provider
from synaptic import ResponseChunk, ResponseMem, Tool, ToolCall
from synaptic.journal import MemoryStore
from synaptic.run import RetryPolicy
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import drive, scripted

PRICES = Prices({"priced": Price(input=2.0, output=10.0, cached_input=0.5, cache_write=2.5)})


def metered(tools, *steps, name="priced"):
    """A scripted model whose every response reports 1000 input (400 cached) and 100 output."""
    model, queue = scripted(tools, "unused"), list(steps)
    model.model = name

    def memory():
        item = queue.pop(0) if queue else "done"
        text, calls = (item, []) if isinstance(item, str) else ("", item)
        return ResponseMem(text, None, tool_calls=calls, input_tokens=1000, output_tokens=100, cached_tokens=400)

    async def stream(**kwargs):
        built = memory()
        for call in built.tool_calls:
            yield ResponseChunk("", function_call=call)
        yield ResponseChunk(built.message, is_final=True, input_tokens=1000, output_tokens=100, cached_tokens=400)

    model.llm.invoke, model.llm.astream = (lambda **kwargs: memory()), stream
    return model


def test_price_arithmetic_and_lookup():
    price = PRICES.price("priced-2026-01")
    assert price is PRICES.table["priced"] and PRICES.price("other") is None and PRICES.price(None) is None
    # 500 fresh x 2 + 400 cached x 0.5 + 100 written x 2.5 + 200 output x 10, per million
    assert price.cost(1000, 200, 400, 100) == pytest.approx((1000 + 200 + 250 + 2000) / 1e6)
    assert Price(input=1.0, output=1.0).cost(1000, 0, 400, 100) == pytest.approx(1000 / 1e6)
    response = ResponseMem("x", None, input_tokens=1000, output_tokens=100, cached_tokens=400)
    assert PRICES.cost("priced", response) == pytest.approx((600 * 2 + 400 * 0.5 + 1000) / 1e6)
    assert PRICES.cost("unknown", response) is None
    table = Prices({"a": {"input": 1.0, "output": 2.0}, "a-large": Price(input=5.0)})
    assert table.price("a-large-v2").input == 5.0 and table.price("a-small").output == 2.0
    entries = [{"model": "a", "input_tokens": 1_000_000}, {"model": "zzz", "input_tokens": 9}, {"model": "a"}]
    assert table.total(entries) == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_runs_report_what_they_spent_and_the_journal_records_cost(mode):
    journal, ledger = Journal(MemoryStore(), prices=PRICES), Ledger()
    tool = make_tool("lookup", lambda: "ok")
    agent = Agent(metered([tool], [ToolCall("lookup", {}, id="c1")], "done"), tools=[tool],
                  journal=journal, ledger=ledger)
    asyncio.run(drive(agent, mode))
    per_call = (600 * 2 + 400 * 0.5 + 100 * 10) / 1e6
    spent = agent.spent
    assert (spent["model_calls"], spent["tool_calls"]) == (2, 1)
    assert (spent["input_tokens"], spent["output_tokens"], spent["cached_tokens"]) == (2000, 200, 800)
    assert spent["cost"] == pytest.approx(2 * per_call) and spent["seconds"] >= 0
    assert [e["cost"] for e in journal.entries(kind="model_response")] == pytest.approx([per_call] * 2)
    assert journal.usage()["cost"] == pytest.approx(2 * per_call)
    assert ledger.of("run_end")[0]["spent"]["model_calls"] == 2
    assert PRICES.total(ledger.of("model")) == pytest.approx(2 * per_call)


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
@pytest.mark.parametrize(
    "budget, limit",
    [
        (Budget(max_tokens=1500), "max_tokens"),
        (Budget(max_tool_calls=0), "max_tool_calls"),
        (Budget(max_cost=0.003, prices=PRICES), "max_cost"),
    ],
)
def test_a_budget_stops_the_run_between_steps(mode, budget, limit):
    tool = make_tool("lookup", lambda: "ok")
    calls = [[ToolCall("lookup", {}, id=f"c{i}")] for i in range(5)]
    agent = Agent(metered([tool], *calls), tools=[tool], budget=budget, max_turns=20)
    with pytest.raises(BudgetExceeded, match=limit):
        asyncio.run(drive(agent, mode))
    assert agent.session.outcome == "exhausted" and agent.spent["model_calls"] <= 2
    assert agent.session.history.entries[-1].tool_results  # the step in progress finished


def test_time_budget_and_configuration_errors():
    def slow():
        time.sleep(0.05)
        return "ok"

    tool = make_tool("slow", slow)
    agent = Agent(metered([tool], [ToolCall("slow", {}, id="c1")]), tools=[tool], budget=Budget(max_seconds=0.01))
    with pytest.raises(BudgetExceeded, match="max_seconds"):
        agent.run("go")
    with pytest.raises(ValueError, match="prices"):
        Budget(max_cost=1.0)
    free = Agent(metered([], "done"))
    assert free.run("go").message == "done" and free.spent["cost"] is None


def failing(error, name="primary"):
    model, state = scripted([], "unused"), {"calls": 0}
    model.model = name

    def invoke(**kwargs):
        state["calls"] += 1
        raise error

    async def stream(**kwargs):
        state["calls"] += 1
        raise error
        yield  # pragma: no cover

    model.llm.invoke, model.llm.astream, model.state = invoke, stream, state
    return model


def answering(text, name):
    model = scripted([], text, text, text)
    model.model = name
    return model


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_fallback_continues_the_run_on_the_next_model(mode):
    primary, backup, ledger, seen = failing(ConnectionError("down")), answering("from backup", "backup"), Ledger(), []
    agent = Agent(primary, fallbacks=[backup], retry=RetryPolicy(retries=1, delay=0), ledger=ledger)
    agent.on("fallback", lambda source, target: seen.append((source, target)))
    result = asyncio.run(drive(agent, mode))
    assert result.message == "from backup" and agent.session.outcome == "completed"
    assert primary.state["calls"] == 2 and seen == [("primary", "backup")]  # retried, then fell back
    entry = ledger.of("fallback")[0]
    assert (entry["source"], entry["target"], entry["error"]) == ("primary", "backup", "ConnectionError")
    assert [type(m).__name__ for m in agent.session.history.entries] == ["UserMem", "ResponseMem"]
    assert agent.model is backup
    asyncio.run(drive(agent, mode, prompt="again"))
    assert primary.state["calls"] == 4  # every run tries the primary first


def test_fallback_chain_exhaustion_and_errors_that_do_not_fall_back():
    first, second = failing(ConnectionError("a"), "one"), failing(TimeoutError("b"), "two")
    third = answering("third", "three")
    agent = Agent(first, fallbacks=[second, third])
    assert agent.run("go").message == "third" and (first.state["calls"], second.state["calls"]) == (1, 1)

    alone = Agent(failing(ConnectionError("a")), fallbacks=[failing(OSError("b"), "two")])
    with pytest.raises(OSError):
        alone.run("go")

    backup = answering("unused", "backup")
    bad_request = Agent(failing(ValueError("bad request")), fallbacks=[backup])
    with pytest.raises(ValueError):
        bad_request.run("go")
    assert backup.prompts == []


def test_no_fallback_after_output_has_started():
    primary = scripted([], "unused")
    backup = answering("backup", "backup")

    async def cut(**kwargs):
        yield ResponseChunk("par")
        raise ConnectionError("cut")

    primary.llm.astream = cut
    agent = Agent(primary, fallbacks=[backup])
    with pytest.raises(ConnectionError):
        asyncio.run(agent.arun("go"))
    assert backup.prompts == [] and agent.session.history.entries[-1].message == "par"


def test_fallback_moves_tools_to_a_real_model_of_another_provider():
    declaration = {"name": "lookup", "description": "", "parameters": {"type": "object"}}
    tool = Tool("lookup", declaration, lambda: "ok", add_to_registry=False)
    primary = Model(Provider.OPENAI, "primary", api_key="unused", instructions="Be brief.")
    backup = Model(Provider.CLAUDE, "backup", api_key="unused")

    def down(**kwargs):
        raise ConnectionError("down")

    primary.llm.invoke = down
    backup.llm.invoke = lambda **kwargs: ResponseMem("from claude", None)
    agent = Agent(primary, tools=[tool], fallbacks=[backup])
    seen = {}
    agent.on("step_end", lambda response: seen.update(tools=[t.name for t in backup.llm.synaptic_tools]))
    assert agent.run("go").message == "from claude"
    assert seen["tools"] == ["lookup"] and backup.history is agent.session.history
    assert primary.llm.synaptic_tools == []
