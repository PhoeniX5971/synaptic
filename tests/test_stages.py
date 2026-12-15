"""Pipelines and flows with agents as stages: one stream, events, journal, pause, abort."""

import asyncio

import pytest
from pydantic import BaseModel

import synaptic
from synaptic import Agent, FinalAnswer, Journal, Pause, ToolCall
from synaptic.journal import MemoryStore
from synaptic.run import Flow, Pipeline, Stage
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import scripted


class Notes(BaseModel):
    points: list[str]


def asked(agent):
    """The prompts an agent received, in order."""
    return [m.message for m in agent.session.history.entries if type(m).__name__ == "UserMem"]


def pair():
    return Agent(scripted([], "notes")), Agent(scripted([], "article"))


async def collect(stream):
    return [chunk async for chunk in stream]


def test_agents_stream_as_tagged_stages_and_each_gets_the_previous_output():
    research, write = pair()
    pipeline, seen = Pipeline([("research", research), ("write", write)]), []
    pipeline.on("stage_start", lambda name, value: seen.append(("start", name, value)))
    pipeline.on("stage_end", lambda name, value: seen.append(("end", name, value)))

    chunks = asyncio.run(collect(pipeline.astream("topic")))

    assert [(c.extensions["stage"], c.text, c.is_final) for c in chunks] == [
        ("research", "notes", False), ("research", "notes", True),
        ("write", "article", False), ("write", "article", True)]
    assert asked(research) == ["topic"] and asked(write) == ["notes"]
    assert pipeline.result == "article" and pipeline.paused is None
    assert seen == [("start", "research", "topic"), ("end", "research", "notes"),
                    ("start", "write", "notes"), ("end", "write", "article")]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_final_answer_reaches_plain_steps_as_an_object_and_agents_as_json(mode):
    final = [ToolCall("final_answer", {"points": ["a", "b"]}, id="f")]
    research = Agent(scripted([], final), extensions=[FinalAnswer(Notes, required=True)])
    write, got = Agent(scripted([], "article")), []
    pipeline = Pipeline([research, lambda notes: got.append(notes) or notes, write, str.upper])

    result = pipeline.run("topic") if mode == "sync" else asyncio.run(pipeline.arun("topic"))

    assert got == [Notes(points=["a", "b"])] and asked(write) == ['{"points":["a","b"]}']
    assert result == "ARTICLE"


def test_every_stage_shares_one_run_and_is_labelled_in_the_journal():
    research, write = pair()
    journal = synaptic.persist(Journal(MemoryStore()))
    try:
        asyncio.run(Pipeline([("research", research), ("write", write)]).arun("topic"))
    finally:
        synaptic.persist(None)
    entries = journal.entries()
    assert len({entry["run_id"] for entry in entries}) == 1
    assert {e["stage"] for e in entries if e["kind"] == "model_request"} == {"research", "write"}
    stages = [(e["kind"], e["stage"], e.get("input", e.get("output"))) for e in entries
              if e["kind"].startswith("stage_")]
    assert stages == [("stage_start", "research", "topic"), ("stage_end", "research", "notes"),
                      ("stage_start", "write", "notes"), ("stage_end", "write", "article")]


def asking_agent(log):
    def ask():
        log.append("asked")
        raise Pause("Publish this?", draft=1)

    tool = make_tool("ask", ask)
    return Agent(scripted([tool], [ToolCall("ask", {}, id="q")], "approved notes"), tools=[tool])


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_a_paused_stage_pauses_the_pipeline_and_resume_continues_from_it(mode):
    log, seen = [], []
    write = Agent(scripted([], "article"))
    pipeline = Pipeline([("review", asking_agent(log)), ("write", write)])
    pipeline.on("paused", seen.append)
    pipeline.on("stage_start", lambda name, value: log.append(name))

    async def run():
        if mode == "sync":
            assert pipeline.run("draft") is None
        elif mode == "async":
            assert await pipeline.arun("draft") is None
        else:
            chunks = await collect(pipeline.astream("draft"))
            assert chunks[-1].extensions["paused"]["call_id"] == "q"
        assert pipeline.paused == {"stage": "review", "call_id": "q", "name": "ask",
                                   "prompt": "Publish this?", "data": {"draft": 1}}
        assert seen == [pipeline.paused] and asked(write) == [] and log == ["review", "asked"]
        if mode == "sync":
            return pipeline.resume("yes")
        if mode == "async":
            return await pipeline.aresume("yes")
        await collect(pipeline.astream_resume("yes"))
        return pipeline.result

    assert asyncio.run(run()) == "article"
    assert pipeline.paused is None and asked(write) == ["approved notes"]
    assert log == ["review", "asked", "write"]  # the paused stage is not started twice


def test_resume_names_the_stage_after_a_restart_and_refuses_without_one():
    reviewer = asking_agent([])
    asyncio.run(Pipeline([("review", reviewer), ("write", Agent(scripted([], "x")))]).arun("d"))
    rebuilt = Pipeline([("review", reviewer), ("write", Agent(scripted([], "article")))])
    with pytest.raises(RuntimeError, match="No stage is paused"):
        rebuilt.resume("yes")
    assert rebuilt.resume("yes", stage="review") == "article"


def test_abort_stops_before_the_next_stage():
    research, write = pair()
    abort = asyncio.Event()
    pipeline = Pipeline([research, lambda notes: abort.set() or notes, write])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pipeline.arun("topic", abort=abort))
    assert asked(write) == []


def test_start_begins_at_a_named_stage_and_names_must_be_unique():
    research, write = pair()
    pipeline = Pipeline([("research", research), ("write", write)])
    assert pipeline.run("my own notes", start="write") == "article"
    assert asked(research) == [] and asked(write) == ["my own notes"]
    with pytest.raises(ValueError, match="Duplicate stage name"):
        Pipeline([("a", str.upper), ("a", str.lower)]).run("x")
    with pytest.raises(ValueError, match="not found"):
        pipeline.run("x", start="missing")


def test_flow_routes_agent_nodes_with_next():
    draft, fix, publish = (Agent(scripted([], text)) for text in ("bad draft", "good draft", "live"))
    flow = Flow()
    flow.add("draft", draft, next=lambda text: "fix" if "bad" in text else "publish")
    flow.add("fix", fix, next="publish")
    flow.add("publish", publish)
    flow.entry("draft")

    chunks = asyncio.run(collect(flow.astream("topic")))

    assert [c.extensions["stage"] for c in chunks if c.is_final] == ["draft", "fix", "publish"]
    assert flow.result == "live" and asked(publish) == ["good draft"]


def test_steps_share_one_context_without_passing_it_through_their_output():
    research, write = pair()
    context = {"question": "why?"}

    def count(state, shared):
        shared["rounds"] = shared.get("rounds", 0) + 1
        return state

    pipeline = Pipeline([
        ("research", Stage(research, save="notes")),
        ("count", count),
        ("write", Stage(write, prompt=lambda state, shared: f"{shared['question']} / {shared['notes']}")),
    ])

    assert pipeline.run("topic", context=context) == "article"
    assert context == {"question": "why?", "notes": "notes", "rounds": 1}
    assert asked(write) == ["why? / notes"]


def test_async_steps_and_routes_read_the_context_and_each_run_gets_its_own():
    flow, seen = Flow(), []

    async def bump(state, shared):
        shared["rounds"] = shared.get("rounds", 0) + 1
        seen.append(shared)
        return state + 1

    flow.add("bump", bump, next=lambda state, shared: "bump" if shared["rounds"] < 3 else None)
    flow.add("old", lambda state: state, next=lambda state: None)
    flow.entry("bump")

    assert asyncio.run(flow.arun(0)) == 3 and asyncio.run(flow.arun(10)) == 13
    assert seen[0] is not seen[-1] and seen[-1] == {"rounds": 3}
    assert flow.run("same", start="old") == "same"


def test_an_object_context_is_saved_by_attribute_and_journalled_per_stage():
    class Shared(BaseModel):
        notes: str = ""

    research, write = pair()
    shared, flow = Shared(), Flow()
    flow.add("research", research, next="write", save="notes")
    flow.add("write", write)
    flow.entry("research")
    journal = synaptic.persist(Journal(MemoryStore()))
    try:
        flow.run("topic", context=shared)
    finally:
        synaptic.persist(None)

    ends = [e for e in journal.entries() if e["kind"] == "stage_end"]
    assert shared.notes == "notes"
    assert [e.get("context") for e in ends] == [{"notes": "notes"}, {"notes": "notes"}]


def test_a_paused_run_keeps_its_context_until_it_is_resumed():
    context = {}
    pipeline = Pipeline([lambda s, shared: shared.update(seen=s) or s,
                         Stage(asking_agent([]), save="answer")])

    assert pipeline.run("go", context=context) is None and pipeline.paused["stage"] == "step_2"
    assert pipeline.resume("yes") == "approved notes"
    assert context == {"seen": "go", "answer": "approved notes"}
