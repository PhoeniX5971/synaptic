"""Run-time control: task state, context compilation, model handoff and delegation."""

from typing import Any, Callable, Dict, List, Optional

from ..core.base import Memory
from ..core.tool import Tool
from ..core._ownership import current_owner
from ..logging import _bus
from ..signal.collector import SignalMode, needs_text_mode
from ..signal.dsl import build_dsl_instructions
from ._delegate import subagent
from . import _steer
from ._extend import AgentExtensible

ContextCompiler = Callable[[List[Memory], Dict[str, Any]], List[Memory]]


class AgentControl(AgentExtensible):
    context: Optional[ContextCompiler] = None
    _signal_mode: SignalMode = SignalMode.NONE
    _handoff: Any = None

    @property
    def task(self) -> Dict[str, Any]:
        """The session's canonical task state; tools and compilers share this object."""
        return self.session.task

    def as_tool(self, name: str, description: str, *, sync: bool = False) -> Tool:
        """This agent as a delegation tool for another agent."""
        return subagent(name, description, self, sync=sync)

    def resume(self, value: Any = None, *, approve: Optional[bool] = None, **kwargs):
        """Continue a paused run: `value` answers the waiting tool call; `approve` decides it."""
        return self.run(None, _resume=(value, approve), **kwargs)  # type: ignore[attr-defined]

    async def aresume(self, value: Any = None, *, approve: Optional[bool] = None, **kwargs):
        return await self.arun(None, _resume=(value, approve), **kwargs)  # type: ignore[attr-defined]

    def astream_resume(self, value: Any = None, *, approve: Optional[bool] = None, **kwargs):
        return self.astream(None, _resume=(value, approve), **kwargs)  # type: ignore[attr-defined]

    def steer(self, message, role: str = "user", *, images=None, audio=None) -> None:
        """Give a running agent more input; it is added before the next model call.

        Safe to call from another task or thread. Never interrupts a model response or
        a tool batch in progress. Raises `NotRunning` when no run is in progress.
        """
        _steer.queue(self, message, role, images, audio)

    def handoff(self, model) -> None:
        """Continue on another model from the next turn boundary, same session and tools.

        Safe to call from an event handler or another task during a run. The response
        being generated finishes on the current model.
        """
        if needs_text_mode(model.provider, self._signal_mode) != self._text_mode:
            raise ValueError("Handoff target must use the same signal mode")
        self._handoff = model

    def _turn_hook(self) -> None:
        """Runs at every turn boundary, before tools are bound for the next model call."""
        target, self._handoff = self._handoff, None
        if target is not None and target is not self.model:
            self._switch(target)
        history = self.session.history
        installed: Any = history.compiler
        owner = getattr(installed, "agent", None)
        if owner is not None and owner is not self:
            # Another agent's projection was left on this history: put back what it replaced.
            history.compiler = installed = installed.prior
            owner = None
        if (self.context is not None or self.extensions) and owner is None:
            compiler, session, prior = self.context, self.session, installed

            def projected(mems):
                if compiler is not None:
                    mems = compiler(mems, session.task)
                elif prior is not None:  # A compiler the consumer set on the history.
                    mems = prior(mems)
                return self._project(mems)

            projected.agent, projected.prior = self, prior  # type: ignore[attr-defined]
            history.compiler = projected

    def _switch(self, target) -> None:
        owner = getattr(target, "_operation_owner", None)
        if owner is not None and owner != current_owner():  # In use by someone else's run.
            raise RuntimeError("Cannot hand off to an active Model")
        self._claim(target)
        previous, tools = self.model, list(self._registry.all().values())
        self._release(previous)
        if not self._text_mode and hasattr(previous, "unbind_tools"):
            previous.unbind_tools(*self._managed_names)
        self._managed_names = set()
        self._base_instructions = target.instructions or self._base_instructions
        self.model = target
        target.history = self.session.history
        if self._text_mode:
            target.instructions = self._base_instructions + build_dsl_instructions(tools)
        else:
            target.instructions = self._base_instructions
            if not hasattr(target, "unbind_tools"):
                target.bind_tools(tools)
        names = {"source": getattr(previous, "model", None), "target": getattr(target, "model", None)}
        _bus.emit({"type": "agent.handoff", "session_id": self.session.id, **names})
        self._note("handoff", **names)
