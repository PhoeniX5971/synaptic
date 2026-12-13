"""A run can stop to wait for a person and continue later, even in another process."""

import asyncio
import json

import pytest

import synaptic
from synaptic import Agent, Journal, Ledger, Pause, Session, ToolCall
from synaptic.journal import MemoryStore
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import drive, scripted


def ask_tool(log):
    def ask(question: str = "ok?"):
        log.append("asked")
        raise Pause("Need a decision", question=question)

    return make_tool("ask", ask)


def effect_tool(log, name="effect"):
    def effect():
        log.append(name)
        return f"{name} done"

    return make_tool(name, effect)


async def resume(agent, mode, *args, **kwargs):
    if mode == "sync":
        return agent.resume(*args, **kwargs)
    if mode == "async":
        return await agent.aresume(*args, **kwargs)
    chunks = [chunk async for chunk in agent.astream_resume(*args, **kwargs)]
    return agent.session.history.entries[-1] if not chunks[-1].extensions.get("paused") else chunks[-1]


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_a_tool_pauses_the_run_and_resume_supplies_its_result(mode):
    log, ledger, seen = [], Ledger(), []
    tools = [effect_tool(log, "before"), ask_tool(log), effect_tool(log, "after")]
    calls = [ToolCall("before", {}, id="a"), ToolCall("ask", {"question": "ship it?"}, id="q"),
             ToolCall("after", {}, id="z")]
    agent = Agent(scripted(tools, calls, "all done"), tools=tools, ledger=ledger)
    agent.on("paused", seen.append)

    async def run():
        if mode == "stream":
            chunks = [chunk async for chunk in agent.astream("go")]
            assert chunks[-1].extensions["paused"]["call_id"] == "q"
            waiting = agent.session.history.entries[-1]
        else:
            waiting = await drive(agent, mode)
        assert waiting.paused == {"call_id": "q", "name": "ask", "prompt": "Need a decision",
                                  "data": {"question": "ship it?"}}
        assert (agent.session.state, agent.session.outcome) == ("paused", "paused")
        assert log == ["before", "asked"] and seen == [waiting.paused]
        statuses = [v["status"] for v in waiting.tool_outcomes.values()]
        assert statuses == ["succeeded", "paused", "not_started"]
        with pytest.raises(ValueError, match="Reconcile"):  # nothing else may run meanwhile
            Agent(scripted([], "x"), session=agent.session).run("something else")
        agent.session.state = "paused"
        return await resume(agent, mode, "yes, ship it")

    final = asyncio.run(run())
    assert final.message == "all done" and agent.session.outcome == "completed"
    exchange = agent.session.history.entries[1]
    assert [r["call_id"] for r in exchange.tool_results] == ["a", "q", "z"]
    assert exchange.tool_results[1]["result"] == "yes, ship it" and exchange.paused is None
    assert log == ["before", "asked", "after"] and "incomplete" not in exchange.extensions
    kinds = [e["kind"] for e in ledger.entries]
    assert kinds.count("model") == 2 and "paused" in kinds and "resumed" in kinds
    assert [e["outcome"] for e in ledger.of("run_end")] == ["paused", "completed"]


@pytest.mark.parametrize("approve", [True, False])
def test_a_permission_check_can_ask_a_reviewer(approve):
    log = []

    def policy(name, args):
        if name == "effect":
            raise Pause("Approve this action?", action=name)
        return True

    tool = effect_tool(log)
    agent = Agent(scripted([tool], [ToolCall("effect", {}, id="e")], "finished"), tools=[tool], permission=policy)
    waiting = agent.run("go")
    assert waiting.paused["prompt"] == "Approve this action?" and log == []
    final = agent.resume("too risky" if not approve else None, approve=approve)
    receipt = agent.session.history.entries[1].tool_results[0]
    assert final.message == "finished"
    if approve:
        assert receipt["result"] == "effect done" and log == ["effect"]
    else:
        assert receipt["error"] == "Denied by reviewer: too risky" and log == []


def test_resume_in_another_process_from_the_journal(tmp_path):
    log = []
    journal = synaptic.persist(tmp_path / "runs.db")
    try:
        tools = [ask_tool(log)]
        first = Agent(scripted(tools, [ToolCall("ask", {}, id="q")]), tools=tools)
        assert first.run("go").paused["call_id"] == "q"
        session_id = first.session.id
        journal.close()

        journal = synaptic.persist(tmp_path / "runs.db")  # a later process
        session = journal.session(session_id)
        assert isinstance(session, Session) and session.outcome == "paused"
        later = Agent(scripted(tools, "resumed and finished"), tools=tools, session=session)
        assert later.resume({"approved_by": "sam"}).message == "resumed and finished"
        assert later.session.history.entries[1].tool_results[0]["result"] == {"approved_by": "sam"}
        kinds = [e["kind"] for e in journal.entries(session_id=session_id)]
        assert kinds.count("paused") == 1 and kinds.count("resumed") == 1
        assert [e["outcome"] for e in journal.entries(kind="run_end")] == ["paused", "completed"]
    finally:
        synaptic.persist(None)
        journal.close()


def test_a_run_can_pause_more_than_once_and_misuse_is_reported():
    log = []
    tools = [ask_tool(log)]
    model = scripted(tools, [ToolCall("ask", {}, id="q1")], [ToolCall("ask", {}, id="q2")], "done")
    agent = Agent(model, tools=tools)
    assert agent.run("go").paused["call_id"] == "q1"
    assert agent.resume("first").paused["call_id"] == "q2"
    assert agent.resume("second").message == "done"
    with pytest.raises(RuntimeError, match="no paused tool call"):
        agent.resume("again")
    answers = [m.tool_results[0]["result"] for m in agent.session.history.entries if getattr(m, "tool_results", None)]
    assert answers == ["first", "second"]
    saved = json.loads(json.dumps(agent.session.to_dict()))
    assert Session.from_dict(saved).history.entries[-1].message == "done"


def test_pause_in_a_parallel_batch_keeps_sibling_results():
    from synaptic import Tool

    async def fast():
        await asyncio.sleep(0.01)
        return "fast done"

    async def ask():
        raise Pause("Which one?")

    meta = {"parallel": True}
    tools = [Tool(n, {"parameters": {"type": "object"}}, f, add_to_registry=False, metadata=meta)
             for n, f in (("fast", fast), ("ask", ask))]
    calls = [ToolCall("fast", {}, id="f"), ToolCall("ask", {}, id="q")]
    agent = Agent(scripted(tools, calls, "done"), tools=tools, max_parallel_tools=2)

    async def run():
        waiting = await agent.arun("go")
        assert waiting.paused["call_id"] == "q" and waiting.tool_results[0]["result"] == "fast done"
        return await agent.aresume("the first")

    assert asyncio.run(run()).message == "done"
    results = agent.session.history.entries[1].tool_results
    assert [r["call_id"] for r in results] == ["f", "q"] and results[1]["result"] == "the first"


def test_a_paused_delegate_pauses_its_lead():
    log = []
    worker = Agent(scripted([ask_tool(log)], [ToolCall("ask", {}, id="q")]), tools=[ask_tool(log)])
    tool = worker.as_tool("research", "Research", sync=True)
    lead = Agent(scripted([tool], [ToolCall("research", {"task": "t"}, id="d")], "lead done"), tools=[tool])
    waiting = lead.run("go")
    assert waiting.paused["call_id"] == "d" and waiting.paused["data"]["delegate"] == "research"
    assert lead.resume("answered for the delegate").message == "lead done"
