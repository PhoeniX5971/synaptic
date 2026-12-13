"""Limits on what one agent run may spend, checked between steps."""

from dataclasses import dataclass
from typing import Any, Optional

from .session import BudgetExceeded


@dataclass
class Budget:
    """Stop a run once it has used more than any of these.

    Limits are checked before each model call and after each tool batch, so the step
    in progress always finishes: a run can overshoot by one step. `max_cost` needs
    `prices`. Token limits count input plus output across all model calls of the run.
    """

    max_tokens: Optional[int] = None
    max_cost: Optional[float] = None
    max_seconds: Optional[float] = None
    max_tool_calls: Optional[int] = None
    prices: Any = None

    def __post_init__(self) -> None:
        if self.max_cost is not None and self.prices is None:
            raise ValueError("max_cost needs prices")

    def check(self, spent: dict) -> None:
        limits = (
            ("max_tokens", spent["input_tokens"] + spent["output_tokens"]),
            ("max_cost", spent["cost"] or 0.0),
            ("max_seconds", spent["seconds"]),
            ("max_tool_calls", spent["tool_calls"]),
        )
        for name, used in limits:
            limit = getattr(self, name)
            if limit is not None and used > limit:
                raise BudgetExceeded(f"Agent exceeded {name}: {used:g} > {limit:g}")
