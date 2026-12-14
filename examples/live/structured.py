"""A run that ends with a validated, typed result instead of free text."""

import asyncio

from pydantic import BaseModel

from _model import build_model
from synaptic import Agent, FinalAnswer

REVIEW = "Arrived two days late and the box was dented, but the headphones sound great and support was kind."


class Verdict(BaseModel):
    sentiment: str
    complaints: list[str]
    praise: list[str]
    score: int


async def main(model) -> None:
    agent = Agent(model, extensions=[FinalAnswer(Verdict, required=True)])
    result = await agent.arun(f"Analyse this customer review, score it from 1 to 5:\n\n{REVIEW}")
    verdict: Verdict = result.output
    print(verdict.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main(build_model()))
