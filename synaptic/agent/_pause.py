"""Find the tool call a run is waiting on, and apply a person's answer to it."""

from ..core.base import ResponseMem


def paused_memory(agent) -> ResponseMem:
    history = agent.session.history
    for memory in reversed([*history.recovery, *history.entries]):
        if isinstance(memory, ResponseMem) and memory.paused:
            return memory
    raise RuntimeError("This session has no paused tool call to resume")


def settle(agent, memory: ResponseMem, value, approve) -> list:
    """Record the answer for the paused call; return the calls that still have to run.

    approve=True runs the paused tool now, skipping the permission check that paused it.
    approve=False records a refusal the model can read. Otherwise `value` becomes the
    tool's result. Calls of the same response that had not started yet run afterwards.
    """
    info = memory.extensions.pop("paused")
    memory.extensions.pop("execution_error", None)
    call = next(item for item in memory.tool_calls if item.id == info["call_id"])
    outcomes = memory.tool_outcomes
    agent._approved = set()
    if approve is True:
        outcomes[call.id]["status"] = "not_started"
        agent._approved = {call.id}
    else:
        refused = approve is False
        text = "Denied by reviewer" + (f": {value}" if value else "")
        receipt = {"name": call.name, "call_id": call.id, **({"error": text} if refused else {"result": value})}
        outcomes[call.id]["status"] = "denied" if refused else "succeeded"
        by_id = {item.get("call_id"): item for item in memory.tool_results}
        by_id[call.id] = receipt
        memory.tool_results = [by_id[item.id] for item in memory.tool_calls if item.id in by_id]
    memory.extensions["execution"] = {"version": 1, "calls": outcomes}
    agent._note("resumed", call_id=call.id, name=call.name, approve=approve)
    return [item for item in memory.tool_calls if outcomes[item.id]["status"] == "not_started"]
