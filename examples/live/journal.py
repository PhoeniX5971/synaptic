"""Record everything a run does, then read back what happened and what it cost."""

import asyncio
import tempfile
from pathlib import Path

import synaptic
from _model import build_model
from synaptic import Agent, autotool


@autotool("The current temperature in a city, in Celsius")
def temperature(city: str) -> float:
    return {"oslo": -3.0, "cairo": 24.5}.get(city.lower(), 15.0)


async def main(model, path: str | None = None) -> None:
    path = path or str(Path(tempfile.mkdtemp()) / "runs.db")
    journal = synaptic.persist(path)
    try:
        agent = Agent(model, tools=[temperature], max_turns=4)
        reply = await agent.arun("Which is warmer right now, Oslo or Cairo?")
        print(reply.message, "\n")

        for entry in journal.entries(session_id=agent.session.id):
            print(f"{entry['seq']:>3}  {entry['kind']}")
        usage = journal.usage()
        print(f"\n{usage['model_calls']} model calls, {usage['tool_calls']} tool calls, "
              f"{usage['input_tokens']} tokens in, {usage['output_tokens']} out")
        print(f"Journal written to {path}")
    finally:
        synaptic.persist(None)


if __name__ == "__main__":
    asyncio.run(main(build_model()))
