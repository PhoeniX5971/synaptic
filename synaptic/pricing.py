"""Turn token counts into money with a price table you supply.

Synaptic ships the arithmetic, not the prices: providers change them often.
"""

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Union

MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """Prices per million tokens. Cached and cache-write rates default to the input rate."""

    input: float = 0.0
    output: float = 0.0
    cached_input: Optional[float] = None
    cache_write: Optional[float] = None

    def cost(self, input_tokens=0, output_tokens=0, cached_tokens=0, cache_write_tokens=0) -> float:
        cached, written = cached_tokens or 0, cache_write_tokens or 0
        fresh = max(0, (input_tokens or 0) - cached - written)
        cached_rate = self.input if self.cached_input is None else self.cached_input
        write_rate = self.input if self.cache_write is None else self.cache_write
        total = fresh * self.input + cached * cached_rate + written * write_rate
        return (total + (output_tokens or 0) * self.output) / MILLION


class Prices:
    """A price table keyed by model name; the longest matching name prefix wins.

        prices = Prices({"gpt-4o-mini": Price(input=0.15, output=0.60, cached_input=0.075)})
        prices.cost("gpt-4o-mini-2024-07-18", response)
    """

    def __init__(self, table: Mapping[str, Union[Price, Mapping[str, float]]], currency: str = "USD"):
        self.currency = currency
        self.table = {
            name: price if isinstance(price, Price) else Price(**price) for name, price in table.items()
        }

    def price(self, model: Optional[str]) -> Optional[Price]:
        if not model:
            return None
        names = [name for name in self.table if model == name or model.startswith(name)]
        return self.table[max(names, key=len)] if names else None

    def cost(self, model: Optional[str], usage: Any) -> Optional[float]:
        """Cost of one response (an object or dict with token counts); None if unpriced."""
        price = self.price(model)
        if price is None:
            return None
        read = usage.get if isinstance(usage, Mapping) else lambda name: getattr(usage, name, None)
        return price.cost(
            read("input_tokens"), read("output_tokens"), read("cached_tokens"), read("cache_write_tokens")
        )

    def total(self, entries: Iterable[Mapping[str, Any]]) -> float:
        """Sum the cost of journal or ledger model entries that name their model."""
        costs = (self.cost(entry.get("model"), entry) for entry in entries)
        return sum(cost for cost in costs if cost is not None)
