"""One-shot dispatch, publishing every receipt before admitting another effect."""

import time

from ..journal._journal import record

from .tool import ToolCall
from .invocation import LocalExecutor
from .base.memory import ResponseMem
from ._execution_state import ExecutionState, admit


def _describe(error) -> str:
    return f"{type(error).__name__}: {error}"


def _prepare(tools, blacklist, call, state):
    state.check()
    if not isinstance(call, ToolCall):
        raise ValueError("Invalid tool call format")
    tool = next((tool for tool in tools if tool.name == call.name), None)
    if tool is None or call.name in blacklist:
        return None
    return state.bind(tool.prepare(call))


def run_tools_sync(tools, blacklist, tool_calls, executor=None, memory=None, abort=None):
    legacy = memory is None
    mem = memory if memory is not None else ResponseMem("", None, tool_calls=tool_calls)
    executor = executor or LocalExecutor()
    with ExecutionState(mem, abort) as state:
        state.check()
        for call in tool_calls:
            result, ms = {"name": call.name, "call_id": call.id}, None
            try:
                invocation = _prepare(tools, blacklist, call, state)
                if invocation is None:
                    result["error"] = "Tool not registered or blacklisted"
                else:
                    admit(executor, invocation)
                    record("tool_call", call_id=call.id, name=call.name, args=call.args)
                    start = time.monotonic()
                    result["result"] = executor.execute(invocation)
                    ms = int((time.monotonic() - start) * 1000)
            except Exception as error:
                record("tool_error", call_id=call.id, name=call.name, error=_describe(error))
                if not legacy:
                    raise
                result["error"] = str(error)
            else:
                kind = "tool_result" if "result" in result else "tool_error"
                record(kind, **{**result, "latency_ms": ms})
            state.record(call, result, ms)
            state.check()
    return (
        [{k: v for k, v in item.items() if k != "call_id"} for item in mem.tool_results]
        if legacy
        else mem.tool_results
    )


async def run_tools_async(tools, blacklist, tool_calls, executor=None, memory=None, abort=None):
    legacy = memory is None
    mem = memory if memory is not None else ResponseMem("", None, tool_calls=tool_calls)
    executor = executor or LocalExecutor()
    with ExecutionState(mem, abort) as state:
        state.check()
        for call in tool_calls:
            result, ms = {"name": call.name, "call_id": call.id}, None
            try:
                invocation = _prepare(tools, blacklist, call, state)
                if invocation is None:
                    result["error"] = "Tool not registered or blacklisted"
                else:
                    admit(executor, invocation)
                    record("tool_call", call_id=call.id, name=call.name, args=call.args)
                    start = time.monotonic()
                    result["result"] = await executor.aexecute(invocation)
                    ms = int((time.monotonic() - start) * 1000)
            except Exception as error:
                record("tool_error", call_id=call.id, name=call.name, error=_describe(error))
                if not legacy:
                    raise
                result["error"] = str(error)
            else:
                kind = "tool_result" if "result" in result else "tool_error"
                record(kind, **{**result, "latency_ms": ms})
            state.record(call, result, ms)
            state.check()
    return (
        [{k: v for k, v in item.items() if k != "call_id"} for item in mem.tool_results]
        if legacy
        else mem.tool_results
    )
