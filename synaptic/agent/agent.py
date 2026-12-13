from ._stream import AgentStream
from typing import Any, Callable, List, Optional

from ..core.base import ResponseMem
from ..core.model import Model
from ..core.tool import Tool, ToolRegistry
from ..signal.collector import SignalMode, needs_text_mode
from ..signal.dsl import DSLParser, build_dsl_instructions
from . import _execution
from ..core.invocation import LocalExecutor
from .events import EventBus
from .session import Session
from ..core._ownership import guarded

from ..core._execution_state import Pause
from ._lifecycle import advance
from ._pause import settle
from ._loop import turns

Permission = Callable[..., Any]  # (name, args[, call_id]) -> bool | Approval, or awaitable


class Agent(AgentStream, _execution.AgentExecution):
    def __init__(
        self,
        model: Model,
        tools: Optional[List[Tool]] = None,
        tool_registry: Optional[ToolRegistry] = None,
        session: Optional[Session] = None,
        max_turns: int = 10,
        permission: Optional[Permission] = None,
        events: Optional[EventBus] = None,
        signals: Optional[EventBus] = None,
        signal_mode: SignalMode = SignalMode.NONE,
        max_protocol_retries: int = 2,
        executor=None,
        policy_required: bool = False,
        max_parallel_tools: int = 1,
        ledger=None,
        context=None,
        tool_errors: str = "raise",
        extensions=None,
        retry=None,
        journal=None,
        budget=None,
        fallbacks=None,
    ) -> None:
        if getattr(model, "_operation_owner", None) is not None:
            raise RuntimeError("Cannot attach an Agent to an active Model")
        if max_turns < 1 or max_protocol_retries < 0:
            raise ValueError(
                "Positive turn budget and nonnegative protocol retry budget required"
            )
        self.model = model
        self.session = session or Session()
        self.max_turns, self.max_parallel_tools = max_turns, max(1, max_parallel_tools)
        self.permission = permission
        self.executor, self.policy_required = executor or LocalExecutor(), policy_required
        self.events = events or EventBus()
        self.signals = signals
        self._registry = tool_registry or ToolRegistry()
        for t in tools or []:
            self._registry.register(t)
        self._base_instructions = model.instructions or ""
        self._signal_mode = signal_mode
        self._text_mode = needs_text_mode(model.provider, signal_mode)
        self._dsl_parser = None
        if self._text_mode:
            self._dsl_parser = DSLParser()
            model.instructions = self._base_instructions + build_dsl_instructions(
                self._registry.all().values()
            )
        else:
            model.bind_tools(list(self._registry.all().values()))
        self._managed_names = set(self._registry.all())
        self.max_protocol_retries = max_protocol_retries
        self.model.history = self.session.history
        if tool_errors not in ("raise", "return"):
            raise ValueError("tool_errors must be raise or return")
        self.context, self.tool_errors = context, tool_errors
        self.extensions, self._outbox, self.retry = tuple(extensions or ()), [], retry
        self.journal, self.budget = journal, budget
        self._primary, self.fallbacks = model, tuple(fallbacks or ())
        for other in self.fallbacks:
            if needs_text_mode(other.provider, signal_mode) != self._text_mode:
                raise ValueError("Fallback models must use the same signal mode")
        for extension in self.extensions:
            extension.attach(self)
        if self.extensions and self._text_mode:
            raise ValueError("Extensions require native tool calling; signal mode is unsupported")
        self._all_tools()  # Reject duplicate tool names at construction.
        if ledger is not None:
            ledger.attach(self)

    def on(self, event: str, fn) -> None:
        return self.events.on(event, fn)

    def register_block(self, name: str, handler=None) -> None:
        if self._dsl_parser is None:
            raise RuntimeError("register_block requires signal mode")
        self._dsl_parser.register(name, handler)

    def _prepare_turn(self):
        self._turn_hook()
        self.model.last_response = None
        self._turn_tools = self._all_tools()
        if not self._text_mode:
            if self.extensions or self._owns_instructions:
                self.model.instructions = self._compose()
            if hasattr(self.model, "unbind_tools"):
                self.model.unbind_tools(*self._managed_names)
                self.model.bind_tools(list(self._turn_tools.values()), replace=True)
            self._managed_names = set(self._turn_tools)

    @guarded
    def run(
        self, prompt: Optional[str], role: str = "user", abort=None, **kwargs
    ) -> ResponseMem:
        """Synchronous driver: real non-streaming model calls and inline tool effects."""
        self._start()
        media = kwargs.pop("images", None), kwargs.pop("audio", None)
        loop = turns(self, prompt, role, *media, abort, kwargs.pop("_resume", None))
        failure: Optional[BaseException] = None
        try:
            self._flush()
            step, result = advance(loop, None)
            while step:
                if step[0] == "model":
                    reply: Any = (self._invoke(step[1], abort, kwargs), True)
                elif step[0] == "emit":
                    reply = self.events.emit(*step[1:])
                elif step[0] == "turn":
                    for extension in self.extensions:
                        reply = extension.before_turn()
                else:
                    try:
                        if step[0] == "resume":
                            calls = settle(self, step[1], *step[2])
                            self._tool_results(calls, step[1], abort, announce=False)
                        else:
                            self._tool_results(step[1].tool_calls, step[1], abort)
                    finally:
                        self._flush()
                    reply = None
                step, result = advance(loop, reply)
            if result.output_name:
                self.events.emit("final", result.output_name, result.output)
            return result
        except Pause as pause:
            failure = pause
            waiting = self._paused()
            self.events.emit("paused", waiting.paused)
            return waiting
        except BaseException as error:
            failure = error
            self._retain_generation_error()
            raise
        finally:
            loop.close()
            self._finish(failure)
