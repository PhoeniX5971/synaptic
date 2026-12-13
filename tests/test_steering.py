"""Steering: input given to a running agent reaches the model at the next turn boundary."""

import asyncio
import json

import pytest

from synaptic import Agent, BudgetExceeded, NotRunning, Session, Tool, ToolCall, UserMem
from tests.test_tool_errors_and_guards import drive, scripted

MODES = ["sync", "async", "stream"]


def tool(name, function):
    declaration = {"name": name, "description": "", "parameters": {"type": "object", "properties": {}}}
    return Tool(name, declaration, function, add_to_registry=False)


def transcript(agent):
    return [(m.role, m.message) for m in agent.session.history.entries if m.message]


@pytest.mark.parametrize("mode", MODES)
def test_input_steered_during_a_tool_reaches_the_next_model_call(mode):
    applied, order = [], []
    work = tool("work", lambda: agent.steer("use metric units") or "ok")
    model = scripted([work], [ToolCall("work", {})], "done")
    agent = Agent(model, tools=[work])
    agent.on("steer_applied", applied.append)
    agent.on("tool_end", lambda call, result: order.append("tool_end"))
    agent.on("steer_applied", lambda count: order.append("steer_applied"))

    final = asyncio.run(drive(agent, mode))
    assert final.message == "done" and len(model.prompts) == 2
    entries = agent.session.history.entries
    assert [type(m).__name__ for m in entries] == ["UserMem", "ResponseMem", "UserMem", "ResponseMem"]
    assert entries[1].tool_results[0]["result"] == "ok"  # The batch finished untouched.
    assert entries[2].message == "use metric units"
    assert applied == [1] and order == ["tool_end", "steer_applied"]


def test_another_task_can_steer_and_several_messages_keep_their_order():
    release, applied = asyncio.Event(), []

    async def wait():
        await release.wait()
        return "ok"

    work = tool("work", wait)
    model = scripted([work], [ToolCall("work", {})], "done")
    agent = Agent(model, tools=[work])
    agent.on("steer_applied", applied.append)

    async def scenario():
        run = asyncio.create_task(agent.arun("go"))
        while not model.prompts:
            await asyncio.sleep(0)
        agent.steer("first")
        agent.steer(UserMem("second", None), images=None)
        release.set()
        return await run

    assert asyncio.run(scenario()).message == "done"
    assert transcript(agent) == [("user", "go"), ("user", "first"), ("user", "second"), ("assistant", "done")]
    assert applied == [2]


@pytest.mark.parametrize("mode", MODES)
def test_steering_while_the_model_answers_continues_the_run(mode):
    model = scripted([], "draft answer", "revised answer")
    agent = Agent(model)
    agent.on("step_end", lambda response: len(model.prompts) == 1 and agent.steer("shorter please"))

    final = asyncio.run(drive(agent, mode))
    assert final.message == "revised answer"
    assert transcript(agent) == [("user", "go"), ("assistant", "draft answer"),
                                 ("user", "shorter please"), ("assistant", "revised answer")]


def test_steering_an_agent_that_is_not_running_is_refused():
    agent = Agent(scripted([], "done"))
    with pytest.raises(NotRunning):
        agent.steer("too early")
    agent.run("go")
    with pytest.raises(NotRunning, match="'done'"):
        agent.steer("too late")
    assert agent.session.pending == []


def test_unreached_input_is_saved_with_the_session_and_leads_the_next_run():
    work = tool("work", lambda: agent.steer("remember the deadline") or "ok")
    agent = Agent(scripted([work], [ToolCall("work", {})]), tools=[work], max_turns=1)
    with pytest.raises(BudgetExceeded):
        agent.run("go")
    assert [m.message for m in agent.session.pending] == ["remember the deadline"]

    saved = json.loads(json.dumps(agent.session.to_dict()))
    restored = Session.from_dict(saved)
    assert [(m.role, m.message) for m in restored.pending] == [("user", "remember the deadline")]
    assert "pending" not in Session().to_dict()

    applied = []
    follow = Agent(scripted([], "done"), session=restored)
    follow.on("steer_applied", applied.append)
    follow.run("continue")
    assert transcript(follow)[-3:] == [("user", "remember the deadline"), ("user", "continue"),
                                       ("assistant", "done")]
    assert applied == [1] and restored.pending == []
