"""Steering: input handed to a running agent, added at its next turn boundary."""

from datetime import datetime, timezone
from typing import Union

from ..core.base import UserMem
from ..core.base.content import media_content


class NotRunning(RuntimeError):
    """`steer` was called on an agent that has no run in progress."""


def queue(agent, message: Union[str, UserMem], role: str, images, audio) -> None:
    """Hold `message` on the session until the loop reaches a turn boundary.

    Appending to a list is atomic, so another task or thread may call this while the
    run is between any two steps.
    """
    if agent.session.state != "running":
        raise NotRunning(
            f"Cannot steer a session that is {agent.session.state!r}; pass the message to run()"
        )
    if not isinstance(message, UserMem):
        created = datetime.now().astimezone(timezone.utc)
        message = UserMem(message, created, role, media_content(images, audio))
    agent.session.pending.append(message)


def apply(agent):
    """Move held input into history; yields the event step when anything was added."""
    pending, count = agent.session.pending, 0
    while pending:
        memory = pending.pop(0)
        agent._note("steer", prompt=memory.message, role=memory.role)
        agent.session.history.add(memory)
        count += 1
    if count:
        yield ("emit", "steer_applied", count)
