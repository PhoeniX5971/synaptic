"""Dispatch a response's tool calls: receipts before observers, batches for parallel tools."""

import copy
from typing import Any, List

from ..core._execution_state import ExecutionState
from ..core.base import ResponseMem
from ..core.tool import ToolCall
from ..signal.events import ToolCallResult as _SignalTCR
from ._delegate import abort_scope
from ._parallel import batches, gather
from ._state import AgentState
from ._toolcall import _atimed, _observed, _timed, aexecute, execute, permitted, prepare  # noqa: F401


def _signal(call, result, ms):
    return _SignalTCR(call=call, result=result, error=result.get("error"), latency_ms=ms)


class AgentExecution(AgentState):
    def _tool_results(
        self, calls: List[ToolCall], memory=None, abort=None, announce=True
    ) -> List[Any]:
        mem = memory if memory is not None else ResponseMem("", None, tool_calls=calls)
        with abort_scope(abort), ExecutionState(mem, abort) as state:
            state.check()
            if memory is not None and announce:
                self.events.emit("step_end", mem)
                state.check()
            for call in calls:
                result, ms, status = _timed(self, call, state, abort)
                state.record(call, result, ms, status)
                self.events.emit("tool_end", copy.deepcopy(call), _observed(result, ms))
                state.check()
                if self.signals:
                    self.signals.emit("ToolCallResult", _signal(call, result, ms))
                self._log_tool(call, result, ms)
                state.check()
        return mem.tool_results

    async def _atool_results(
        self, calls: List[ToolCall], memory=None, abort=None, announce=True
    ) -> List[Any]:
        mem = memory if memory is not None else ResponseMem("", None, tool_calls=calls)
        with abort_scope(abort), ExecutionState(mem, abort) as state:
            state.check()
            if memory is not None and announce:
                await self.events.aemit("step_end", mem)
                state.check()
            for batch in batches(self, calls):
                outcomes = await gather(self, batch, lambda c: _atimed(self, c, state, abort))
                # Receipts are published in call order before any observer or failure.
                done = [(c, o) for c, o in zip(batch, outcomes) if not isinstance(o, BaseException)]
                for call, (result, ms, status) in done:
                    state.record(call, result, ms, status)
                failed = next((o for o in outcomes if isinstance(o, BaseException)), None)
                for call, (result, ms, _) in done:
                    await self.events.aemit(
                        "tool_end", copy.deepcopy(call), _observed(result, ms)
                    )
                    if self.signals:
                        await self.signals.aemit("ToolCallResult", _signal(call, result, ms))
                    self._log_tool(call, result, ms)
                    if failed is None:
                        state.check()
                if failed is not None:  # Raised only after siblings that ran were reported.
                    raise failed
        return mem.tool_results
