"""Structured approvals: a reason for the model, edited arguments, and the call ID."""

import asyncio

import pytest

from synaptic import Agent, Approval, Journal, Tool, ToolCall
from synaptic.journal import MemoryStore
from tests.test_tool_errors_and_guards import drive, scripted

MODES = ["sync", "async", "stream"]


def adder(ran):
    declaration = {"name": "add", "description": "", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"]}}
    return Tool("add", declaration, lambda a, b: ran.append((a, b)) or a + b, add_to_registry=False)


def run(mode, permission, **options):
    ran, seen = [], []
    tool = adder(ran)
    agent = Agent(scripted([tool], [ToolCall("add", {"a": 1, "b": 2}, id="c1")], "done"),
                  tools=[tool], permission=permission, **options)
    agent.on("approval_requested", lambda call: seen.append(("requested", call.id, dict(call.args))))
    agent.on("approval_resolved", lambda call, decision: seen.append(("resolved", call.id, decision)))
    agent.on("tool_end", lambda call, result: seen.append(("tool_end", call.id)))
    final = asyncio.run(drive(agent, mode))
    assert final.message == "done"
    return agent.session.history.entries[1].tool_results[0], ran, seen


@pytest.mark.parametrize("mode", MODES)
def test_a_denial_reason_reaches_the_model_and_events_surround_the_decision(mode):
    decision = Approval.deny("production database; ask the owner first")
    result, ran, seen = run(mode, lambda name, args: decision)
    assert result == {"name": "add", "call_id": "c1",
                      "error": "Permission denied: production database; ask the owner first"}
    assert ran == []
    assert seen == [("requested", "c1", {"a": 1, "b": 2}), ("resolved", "c1", decision), ("tool_end", "c1")]


@pytest.mark.parametrize("mode", MODES)
def test_edited_arguments_run_in_place_of_the_models_and_are_validated(mode):
    journal = Journal(MemoryStore())
    result, ran, _ = run(mode, lambda name, args: Approval.edit({"a": 10, "b": 5}), journal=journal)
    assert result["result"] == 15 and ran == [(10, 5)]
    assert journal.entries(kind="tool_call")[0]["args"] == {"a": 10, "b": 5}
    approval = journal.entries(kind="approval")[0]
    assert (approval["call_id"], approval["allow"], approval["args"]) == ("c1", True, {"a": 10, "b": 5})

    # Invalid edits never run and are reported to the model, even when tool errors raise.
    result, ran, _ = run(mode, lambda name, args: Approval.edit({"a": "ten"}))
    assert ran == [] and result["error"].startswith("Edited arguments rejected: ")


@pytest.mark.parametrize("mode", MODES)
def test_plain_bool_callbacks_behave_as_before(mode):
    result, ran, seen = run(mode, lambda name, args: False)
    assert result == {"name": "add", "call_id": "c1", "error": "Permission denied"} and ran == []
    assert seen[1][2] == Approval(False)
    result, ran, _ = run(mode, lambda name, args: True)
    assert result["result"] == 3 and ran == [(1, 2)]
    result, ran, _ = run(mode, lambda name, args: Approval())
    assert result["result"] == 3


def test_callbacks_that_declare_call_id_receive_it_and_async_ones_are_awaited():
    given = []

    async def review(name, args, call_id):
        given.append((name, dict(args), call_id))
        return Approval.deny("not now")

    result, _, _ = run("async", review)
    assert given == [("add", {"a": 1, "b": 2}, "c1")] and result["error"] == "Permission denied: not now"


def test_no_approval_events_without_a_policy():
    result, ran, seen = run("sync", None)
    assert result["result"] == 3 and seen == [("tool_end", "c1")]
