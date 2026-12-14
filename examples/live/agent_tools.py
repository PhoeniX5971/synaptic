"""An agent that calls tools until it can answer, with events printed as it works."""

import asyncio

from _model import build_model
from synaptic import Agent, autotool

STOCK = {"keyboard": 12, "monitor": 0, "webcam": 5}
PRICES = {"keyboard": 49.0, "monitor": 189.0, "webcam": 35.5}


@autotool("How many units of an item are in stock")
def stock(item: str) -> int:
    return STOCK.get(item.lower(), 0)


@autotool("The unit price of an item in euros")
def price(item: str) -> float:
    return PRICES[item.lower()]


async def main(model) -> None:
    agent = Agent(model, tools=[stock, price], max_turns=6, tool_errors="return")
    agent.on("tool_start", lambda call: print(f"  -> {call.name}({call.args})"))
    agent.on("tool_end", lambda call, result: print(f"  <- {result.get('result', result.get('error'))}"))

    reply = await agent.arun("I want 3 keyboards and 1 monitor. What can I buy today, and for how much?")
    print(reply.message)


if __name__ == "__main__":
    asyncio.run(main(build_model(instructions="You are a shop assistant. Check stock and price with the tools.")))
