"""One tool call: preparation, policy, execution and timing, for sync and async dispatch."""

import asyncio
import copy
import inspect
import time
from dataclasses import replace

from ..core._awaitables import require_sync
from ..core._execution_state import admit, check_cancelled
from ..core.invocation import LocalExecutor
from ..journal._journal import record as _record
from ..logging import _bus
from ..core.tool import ToolCall
from ..core.progress import ProgressSink, reporting
from .approval import verdict, wants_call_id


def prepare(agent, call):
    if call.name in agent.model.blacklist:
        raise PermissionError("Tool is blacklisted")
    tool = getattr(agent, "_turn_tools", agent._registry.all()).get(call.name)
    if tool is None:
        raise ValueError("Tool not registered")
    return tool.prepare(call)


def permitted(agent, invocation):
    if invocation.call_id in getattr(agent, "_approved", ()):
        return True  # A reviewer approved exactly this call when resuming.
    policy = agent.permission
    if policy is None:
        if getattr(agent, "policy_required", False):
            raise PermissionError("An execution policy is required")
        return True
    extra = {"call_id": invocation.call_id} if wants_call_id(policy) else {}
    return policy(invocation.name, invocation.arguments, **extra)


def _reviewed(agent, call, invocation):
    """Ask the policy about one call: (invocation, arguments to run) or (None, receipt).

    Events and the journal entry surround the decision only when a policy exists and a
    reviewer has not already approved this exact call.
    """
    asked = agent.permission is not None and call.id not in getattr(agent, "_approved", ())
    if asked:
        yield "emit", "approval_requested", (copy.deepcopy(call),)
    decision = verdict((yield "permit", invocation))
    if asked:
        edited = decision.allow and decision.args is not None
        _record("approval", agent, call_id=call.id, name=call.name, allow=decision.allow,
                reason=decision.reason, **({"args": decision.args} if edited else {}))
        yield "emit", "approval_resolved", (copy.deepcopy(call), decision)
    if not decision.allow:
        return None, {"name": call.name, "call_id": call.id, "error": decision.denial}
    if decision.args is None:
        return invocation, call.args
    try:  # Edited arguments get the same validation as the model's own.
        edited_call = ToolCall(call.name, decision.args, id=call.id)
        invocation = replace(prepare(agent, edited_call), _dispatch=invocation._dispatch)
    except Exception as error:
        text = f"Edited arguments rejected: {type(error).__name__}: {error}"
        return None, {"name": call.name, "call_id": call.id, "error": text}
    return invocation, decision.args


def execute(agent, call, state=None, abort=None):
    return _timed(agent, call, state, abort)[0]


def _failed(agent, call, error):
    """Error receipt and whether this tool's failures go back to the model."""
    tool = (getattr(agent, "_turn_tools", None) or agent._registry.all()).get(call.name)
    mode = (tool.metadata.get("errors") if tool else None) or getattr(agent, "tool_errors", "raise")
    receipt = {"name": call.name, "call_id": call.id, "error": f"{type(error).__name__}: {error}"}
    return receipt, mode == "return"


def _ms(start):
    return int((time.monotonic() - start) * 1000)


def _observed(result, latency_ms):
    """Observer copy of a receipt; timing never enters history or provider requests."""
    return {**copy.deepcopy(result), "latency_ms": latency_ms}


def _steps(agent, call, state=None, abort=None):
    """One tool call, written once: the receipt, executor-only latency and status.

    A generator so the same logic serves sync and async dispatch. It yields what the
    driver must do (emit an event, ask the policy, execute) and receives the outcome;
    an exception from that work is thrown back in at the yield.
    """
    check_cancelled(abort)
    try:
        invocation = prepare(agent, call)
    except Exception as error:  # Unknown tool or invalid arguments: no effect started.
        receipt, returned = _failed(agent, call, error)
        if not returned:
            raise
        return receipt, 0, "failed"
    if state:
        invocation = state.bind(invocation)
    yield "emit", "tool_start", (copy.deepcopy(call),)
    check_cancelled(abort)
    invocation, outcome = yield from _reviewed(agent, call, invocation)
    check_cancelled(abort)
    if invocation is None:
        return outcome, 0, "denied"
    executor = getattr(agent, "executor", LocalExecutor())
    admit(executor, invocation)
    _record("tool_call", agent, call_id=call.id, name=call.name, args=outcome)  # before it runs
    start = time.monotonic()
    try:
        with _bus.current().scope(call_id=invocation.call_id):
            value = yield "execute", executor, invocation, call
    except Exception as error:
        receipt, returned = _failed(agent, call, error)
        if returned:
            return receipt, _ms(start), "failed"
        _record("tool_error", agent, **receipt, latency_ms=_ms(start))
        yield "emit", "tool_error", (copy.deepcopy(call), _observed(receipt, _ms(start)))
        raise
    receipt = {"name": invocation.name, "call_id": invocation.call_id, "result": value}
    return receipt, _ms(start), "succeeded"


def _advance(steps, reply, failure):
    """Feed the last outcome to the step generator: (next step, None) or (None, result)."""
    try:
        return (steps.throw(failure) if failure is not None else steps.send(reply)), None
    except StopIteration as done:
        return None, done.value


def _timed(agent, call, state=None, abort=None):
    """Synchronous driver for `_steps`."""
    steps, reply, failure = _steps(agent, call, state, abort), None, None
    while True:
        step, result = _advance(steps, reply, failure)
        if step is None:
            return result
        reply = failure = None
        try:
            if step[0] == "emit":
                agent.events.emit(step[1], *step[2])
            elif step[0] == "permit":
                reply = require_sync(permitted(agent, step[1]), "Async permission requires arun()")
            else:
                emit = lambda *args: agent.events.emit("tool_progress", *args)  # noqa: E731
                with reporting(ProgressSink(step[3], emit)):
                    reply = require_sync(step[1].execute(step[2]), "Async executor requires arun()")
        except BaseException as error:
            failure = error


async def _areport(agent, executor, invocation, call):
    """Execute with live progress; every report is delivered before the outcome is."""

    async def emit(*args):
        await agent.events.aemit("tool_progress", *args)

    sink = ProgressSink(call, emit, asyncio.get_running_loop())
    try:
        with reporting(sink):
            return await executor.aexecute(invocation)
    finally:
        await sink.aclose()


async def aexecute(agent, call, state=None, abort=None):
    return (await _atimed(agent, call, state, abort))[0]


async def _atimed(agent, call, state=None, abort=None):
    """Asynchronous driver for `_steps`."""
    steps, reply, failure = _steps(agent, call, state, abort), None, None
    while True:
        step, result = _advance(steps, reply, failure)
        if step is None:
            return result
        reply = failure = None
        try:
            if step[0] == "emit":
                await agent.events.aemit(step[1], *step[2])
            elif step[0] == "permit":
                reply = permitted(agent, step[1])
                if inspect.isawaitable(reply):
                    reply = await reply
            else:
                reply = await _areport(agent, *step[1:])
        except BaseException as error:
            failure = error
