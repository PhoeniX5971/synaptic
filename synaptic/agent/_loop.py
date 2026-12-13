"""The one agent loop. It decides; a driver performs the model call and tool effects.

`turns` is a plain generator so the same control flow serves the synchronous driver
(`Agent.run`) and the streaming driver (`Agent.astream`; `Agent.arun` drains it).
It yields ("model", role) and expects (response, final_seen) back, then yields
("tools", response) and expects the driver to have dispatched that response's calls.
("emit", event, *args) asks the driver to deliver an event before the loop goes on,
and ("turn",) to give each extension its turn-boundary hook.
"""

from ..core._execution_state import check_cancelled
from ._pause import paused_memory
from ._steer import apply as steered
from .session import BudgetExceeded

PROTOCOL_REPROMPT = (
    "No <tool> or <final> emitted. Emit <tool> to continue or <final></final> to finish."
)


def turns(agent, prompt, role, images=None, audio=None, abort=None, resume=None):
    if resume is None:
        yield from steered(agent)  # Input left over from an earlier run came first.
        agent._add_user(prompt, role, images, audio)
    retries, agent._final = 0, None
    for _ in range(agent.max_turns):
        check_cancelled(abort)
        if resume is None:  # A waiting tool call is settled before anything is added.
            yield from steered(agent)
            if agent.extensions:
                yield ("turn",)
        agent._check_budget()
        agent._prepare_turn()
        if resume is not None:  # Pick up at the tool call that was waiting for a person.
            memory, final_seen = paused_memory(agent), True
            agent.pending_calls = tuple(memory.tool_calls)
            yield ("resume", memory, resume)
            resume, role = None, "user"
            agent._spend(None, 0)
        else:
            memory, final_seen = yield ("model", role)
            agent.session.history.add(memory)
            agent.pending_calls = tuple(memory.tool_calls)
            yield ("tools", memory)
            role = "user"
            agent._spend(memory, len(memory.tool_calls))
        if agent._conclude(memory):  # A tool asked to end the run with a result.
            return memory
        if memory.tool_calls:
            retries = 0
            continue
        if agent.session.pending:  # Steered while answering: the answer is not the end.
            continue
        if agent._text_mode and agent.signals and not final_seen:
            if retries >= agent.max_protocol_retries:
                raise BudgetExceeded("Agent reached max_protocol_retries")
            retries += 1
            agent._add_user(PROTOCOL_REPROMPT, "user")
            continue
        refusal = agent.blockers()
        if not refusal:
            return memory
        agent._add_user("\n".join(refusal), "user")  # Extensions refuse to finish yet.
    raise BudgetExceeded("Agent reached max_turns")
