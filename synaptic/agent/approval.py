"""A permission decision with more to say than yes or no."""

import inspect
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Approval:
    """What a permission callback may return in place of a bool.

    `reason` is told to the model when the call is denied. `args`, when the call is
    allowed, replaces the model's arguments; they are validated like the originals.
    """

    allow: bool = True
    reason: Optional[str] = None
    args: Optional[dict] = None

    @classmethod
    def deny(cls, reason: Optional[str] = None) -> "Approval":
        return cls(False, reason)

    @classmethod
    def edit(cls, args: dict, reason: Optional[str] = None) -> "Approval":
        """Allow the call, but run it with `args`."""
        return cls(True, reason, dict(args))

    @property
    def denial(self) -> str:
        return f"Permission denied: {self.reason}" if self.reason else "Permission denied"


def verdict(reply: Any) -> Approval:
    """Any callback result as an Approval; a plain truthy or falsy value still works."""
    return reply if isinstance(reply, Approval) else Approval(bool(reply))


def wants_call_id(policy) -> bool:
    """Whether the callback declares `call_id` (or **kwargs) and so should be given it."""
    try:
        parameters = inspect.signature(policy).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "call_id" or p.kind is p.VAR_KEYWORD for p in parameters)
