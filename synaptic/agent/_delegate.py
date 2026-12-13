"""Expose an agent as a tool so another agent can delegate a task to it."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..core._execution_state import Pause
from ..core.tool import Tool
from .session import BudgetExceeded

_abort: ContextVar[Any] = ContextVar("synaptic_agent_abort", default=None)


@contextmanager
def abort_scope(abort):
    """Expose the running agent's abort event to delegation tools it dispatches."""
    token = _abort.set(abort)
    try:
        yield
    finally:
        _abort.reset(token)


def subagent(name: str, description: str, source: Any, *, sync: bool = False) -> Tool:
    """Build a delegation tool from an Agent or a zero-argument Agent factory.

    A factory yields a fresh agent per call and is marked parallel-safe. A single
    Agent is reused: it keeps its history between delegations and runs one at a
    time. The delegate needs its own Model instance, session and budgets.
    """
    factory = not hasattr(source, "arun")

    def pick():
        agent: Any = source() if factory else source
        if agent.session.state != "idle":
            agent.session.reset()
        return agent

    def answer(agent, result) -> Any:
        # A delegate that ended through a final tool has no text: return its result.
        if result.paused:  # The delegate is waiting for a person: so is its lead.
            raise Pause(result.paused["prompt"], delegate=name, **result.paused["data"])
        if result.output_name:
            return agent.session.extensions["final"]["output"]
        return result.message

    def exhausted(error) -> RuntimeError:
        # The lead's own budget is intact; do not let it be reported as exhausted.
        return RuntimeError(f"Delegate {name} did not finish: {error}")

    async def delegate(task: str) -> Any:
        agent = pick()
        try:
            return answer(agent, await agent.arun(task, abort=_abort.get()))
        except BudgetExceeded as error:
            raise exhausted(error) from error

    def delegate_sync(task: str) -> Any:
        agent = pick()
        try:
            return answer(agent, agent.run(task, abort=_abort.get()))
        except BudgetExceeded as error:
            raise exhausted(error) from error

    declaration = {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Complete, self-contained task."}
            },
            "required": ["task"],
        },
    }
    return Tool(
        name,
        declaration,
        delegate_sync if sync else delegate,
        add_to_registry=False,
        metadata={"subagent": True, "parallel": factory},
    )
