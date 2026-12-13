"""Regressions for defects found in the production-readiness review of the agent layer."""

import asyncio

import pytest
from pydantic import BaseModel

from synaptic import Agent, EventBus, FinalAnswer, Ledger, Model, Provider, ResponseChunk, Session
from synaptic import Skill, Skills, Todo, Todos, Tool, ToolCall, UserMem
from synaptic.agent.session import BudgetExceeded
from synaptic.providers._chat_history import history_messages
from synaptic.run import replay
from synaptic.run.replay import inputs
from synaptic.signal import SignalMode
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import drive, scripted


class Draft(BaseModel):
    title: str


def real_tool(name):
    declaration = {"name": name, "description": "", "parameters": {"type": "object"}}
    return Tool(name, declaration, lambda: "ok", add_to_registry=False)


def extensions():
    skills = Skills([Skill("s1", "Skill one", "Do it the s1 way.", [real_tool("s1_tool")])])
    return [Todos([Todo("step", required=True)], placement="instructions"), skills]


def final(call_id="f1"):
    return ToolCall("final_answer", {"title": "T"}, id=call_id)


def test_shared_model_is_handed_back_clean_between_agents():
    model = Model(Provider.OPENAI, "fixture", api_key="unused", instructions="Base.")
    for _ in range(3):
        agent = Agent(model, extensions=extensions())
        agent._start()
        agent.extensions[1].load("s1")
        agent._prepare_turn()
        assert model.instructions.count("Skills you can load") == 1
        assert model.instructions.count("Todo list") == 1 and "s1 way" in model.instructions
        assert "s1_tool" in {t.name for t in model.llm.synaptic_tools}
        agent._finish()
        assert model.instructions == "Base."
    plain = Agent(model)
    plain._prepare_turn()
    assert model.llm.synaptic_tools == [] and model.instructions == "Base."


def test_handoff_and_back_does_not_stack_instructions():
    first = Model(Provider.OPENAI, "a", api_key="unused", instructions="Base.")
    second = Model(Provider.OPENAI, "b", api_key="unused")
    agent = Agent(first, extensions=extensions())
    agent._start()
    for target in (second, first, second, first):
        agent._prepare_turn()
        agent.handoff(target)
    agent._prepare_turn()
    assert first.instructions.count("Skills you can load") == 1
    assert second.instructions == "Base." and second.llm.synaptic_tools == []
    agent._finish()
    assert first.instructions == "Base."


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
@pytest.mark.parametrize("outer", [ValueError, asyncio.CancelledError])
def test_outcome_ignores_an_exception_being_handled_by_the_caller(mode, outer):
    ledger = Ledger()
    agent = Agent(scripted([], "fine"), ledger=ledger)

    async def run():
        try:
            raise outer("primary failed")
        except outer:
            return await drive(agent, mode)

    assert asyncio.run(run()).message == "fine"
    assert (agent.session.state, agent.session.outcome) == ("done", "completed")
    assert ledger.of("run_end")[0]["outcome"] == "completed"


def test_final_result_belongs_to_the_run_that_produced_it():
    agent = Agent(scripted([], [final()], "plain text"), extensions=[FinalAnswer(Draft)])
    assert agent.run("one").output == Draft(title="T")
    assert agent.session.extensions["final"]["output"] == {"title": "T"}
    agent.session.reset()
    assert agent.run("two").output is None and "final" not in agent.session.extensions

    def finish_then_fail():
        failing.finish({"early": True})
        return "ok"

    def boom():
        raise LookupError("boom")

    tools = [make_tool("finish", finish_then_fail), make_tool("boom", boom)]
    calls = [ToolCall("finish", {}, id="a"), ToolCall("boom", {}, id="b")]
    failing = Agent(scripted(tools, calls), tools=tools)
    with pytest.raises(LookupError):
        failing.run("go")
    assert failing.session.outcome == "failed" and "final" not in failing.session.extensions


@pytest.mark.parametrize("sync", [True, False])
def test_subagent_final_result_reaches_the_lead(sync):
    worker = Agent(scripted([], [final()]), extensions=[FinalAnswer(Draft)])
    tool = worker.as_tool("research", "Research", sync=sync)
    lead = Agent(scripted([tool], [ToolCall("research", {"task": "t"}, id="L1")], "done"), tools=[tool])
    asyncio.run(drive(lead, "sync" if sync else "async"))
    assert lead.session.history.entries[1].tool_results[0]["result"] == {"title": "T"}


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_failure_before_any_output_leaves_the_session_resumable(mode):
    model = scripted([], "unused")

    def down(**kwargs):
        raise ConnectionError("provider down")

    async def down_stream(**kwargs):
        raise ConnectionError("provider down")
        yield  # pragma: no cover

    model.llm.invoke, model.llm.astream = down, down_stream
    agent = Agent(model)
    with pytest.raises(ConnectionError):
        asyncio.run(drive(agent, mode))
    assert [type(m).__name__ for m in agent.session.history.entries] == ["UserMem"]
    agent.session.reset()
    recovered = Agent(scripted([], "back"), session=agent.session)
    assert asyncio.run(drive(recovered, mode, prompt=None)).message == "back"


def test_replay_uses_only_the_prompt_that_started_a_run():
    ledger = Ledger()
    update = ToolCall("todo_update", {"id": "r1", "status": "done"}, id="u")
    agent = Agent(scripted([], "done?", [update], "done"), extensions=[Todos([Todo("x", required=True)])], ledger=ledger)
    agent.run(None)
    assert len(ledger.of("input")) == 1 and "Required todo items" in ledger.of("input")[0]["prompt"]
    assert inputs(ledger) == [{"prompt": None, "role": "user"}]


def test_replay_on_the_recording_agent_leaves_the_source_ledger_alone():
    ledger = Ledger()
    agent = Agent(scripted([], "one", "two"), ledger=ledger)
    agent.run("go")
    before = ledger.entries
    fresh = replay(ledger, agent)
    assert ledger.entries == before and agent.ledger is ledger
    assert [e["kind"] for e in fresh.entries] == ["run_start", "input", "model", "run_end"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_queued_events_survive_a_failed_batch_and_calls_outside_a_run(mode):
    def boom():
        raise LookupError("boom")

    tools, seen = [make_tool("boom", boom)], []
    calls = [ToolCall("todo_update", {"id": "r1", "status": "done"}, id="u"), ToolCall("boom", {}, id="b")]
    agent = Agent(scripted(tools, calls), tools=tools, extensions=[Todos([Todo("x", required=True)])])
    agent.on("todo_updated", lambda item: seen.append(item["status"]))
    with pytest.raises(LookupError):
        asyncio.run(drive(agent, mode))
    assert seen == ["done"] and agent._outbox == []

    loaded = []
    skills = Skills([Skill("s1", "Skill one")])
    other = Agent(scripted([], "ok"), extensions=[skills])
    other.on("skill_loaded", loaded.append)
    skills.load("s1")
    asyncio.run(drive(other, mode))
    assert loaded == ["s1"]


def test_parallel_siblings_of_a_failed_call_are_still_reported():
    async def good():
        await asyncio.sleep(0.01)
        return "ok"

    async def bad():
        raise LookupError("boom")

    meta = {"parallel": True}
    tools = [
        Tool(name, {"parameters": {"type": "object"}}, fn, add_to_registry=False, metadata=meta)
        for name, fn in (("good", good), ("bad", bad))
    ]
    ledger = Ledger()
    calls = [ToolCall("good", {}, id="g"), ToolCall("bad", {}, id="b")]
    agent = Agent(scripted(tools, calls), tools=tools, max_parallel_tools=2, ledger=ledger)
    with pytest.raises(LookupError):
        asyncio.run(agent.arun("go"))
    kinds = [(e["kind"], e.get("name")) for e in ledger.entries if e["kind"].startswith("tool")]
    assert ("tool_end", "good") in kinds and ("tool_error", "bad") in kinds
    assert ledger.summary()["tool_calls"] == ["good"]


def test_extensions_chain_a_consumer_compiler_and_do_not_leak_to_other_agents():
    session = Session()
    session.history.compiler = lambda mems: [UserMem("consumer view", None), *mems[-1:]]
    first = Agent(scripted([], "one"), session=session, extensions=[Todos([Todo("x")])])
    first.run("go")
    sent = [m["content"] for m in history_messages(session.history, "", {})]
    assert sent[0] == "consumer view" and "Todo list" in sent[-1]
    session.reset()
    second = Agent(scripted([], "two"), session=session)
    second.run("again")
    sent = [m["content"] for m in history_messages(session.history, "", {})]
    assert sent[0] == "consumer view" and not any("Todo list" in text for text in sent)


def test_closing_the_stream_at_the_result_chunk_is_a_completed_run():
    agent = Agent(scripted([], [final()]), extensions=[FinalAnswer(Draft)])

    async def run():
        stream = agent.astream("go")
        async for chunk in stream:
            if chunk.extensions.get("output_name"):
                break
        await stream.aclose()

    asyncio.run(run())
    assert (agent.session.state, agent.session.outcome) == ("done", "completed")


def test_duplicate_tool_names_and_unsupported_modes_are_rejected_at_construction():
    with pytest.raises(ValueError, match="more than one extension"):
        Agent(scripted([], "x"), extensions=[FinalAnswer(Draft), FinalAnswer(Draft)])
    with pytest.raises(ValueError, match="both registered and offered"):
        Agent(scripted([], "x"), tools=[make_tool("final_answer", lambda: "")], extensions=[FinalAnswer(Draft)])
    skills = Skills([Skill("s", "S", tools=[real_tool("todo_add")])], preload_tools=True)
    with pytest.raises(ValueError, match="more than one extension"):
        Agent(scripted([], "x"), extensions=[Todos(), skills])
    with pytest.raises(ValueError, match="native tool calling"):
        Agent(scripted([], "x"), signal_mode=SignalMode.TEXT, signals=EventBus(), extensions=[FinalAnswer(Draft)])


def test_delegate_budget_exhaustion_does_not_exhaust_the_lead():
    worker = Agent(scripted([make_tool("spin", lambda: "x")], [ToolCall("spin", {}, id="s")]), max_turns=1)
    worker._registry.register(make_tool("spin", lambda: "x"))
    tool = worker.as_tool("work", "Work", sync=True)
    lead = Agent(scripted([tool], [ToolCall("work", {"task": "t"}, id="w")]), tools=[tool])
    with pytest.raises(RuntimeError, match="Delegate work did not finish") as caught:
        lead.run("go")
    assert not isinstance(caught.value, BudgetExceeded)
    assert lead.session.outcome == "failed" and worker.session.outcome == "exhausted"


def test_required_todos_follow_a_swapped_session():
    todos = Todos([Todo("x", required=True)])
    agent = Agent(scripted([], "one", "two", "three"), max_turns=1, extensions=[todos])
    with pytest.raises(BudgetExceeded):
        agent.run("go")
    agent.session = Session()
    assert [item.id for item in todos.open_required()] == ["r1"]
    with pytest.raises(BudgetExceeded):
        agent.run("go")


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_a_finished_session_accepts_a_follow_up_run_without_reset(mode):
    agent = Agent(scripted([], "one", "two"))

    async def run():
        await drive(agent, mode, prompt="first")
        second = await drive(agent, mode, prompt="second")
        return second.message

    assert asyncio.run(run()) == "two"
    assert [m.message for m in agent.session.history.entries] == ["first", "one", "second", "two"]
    agent.session.state = "running"
    with pytest.raises(RuntimeError, match="running"):
        agent.run("third")
