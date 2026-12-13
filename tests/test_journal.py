"""Opt-in persistence: everything a run did reaches the store, for any model path."""

import asyncio
import json
import warnings

import pytest
from pydantic import BaseModel

import synaptic
from synaptic import Agent, FinalAnswer, Journal, JournalError, ResponseChunk, ResponseMem, Session
from synaptic import Skill, Skills, Todo, Todos, ToolCall
from synaptic.core import _runner
from synaptic.journal import JSONLStore, MemoryStore, SQLiteStore, current, runs, usage
from synaptic.logging import _bus
from synaptic.run import RetryPolicy
from tests.test_execution_recovery import make_tool
from tests.test_tool_errors_and_guards import drive, scripted


class Draft(BaseModel):
    title: str


def kinds(journal, **filters):
    return [entry["kind"] for entry in journal.entries(**filters)]


def tooled(journal=None, **options):
    tool = make_tool("lookup", lambda: {"rows": 3})
    model = scripted([tool], [ToolCall("lookup", {}, id="c1")], "done")
    return Agent(model, tools=[tool], journal=journal, **options)


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_an_agent_run_is_recorded_in_order_with_linking_ids(mode):
    journal = Journal(MemoryStore())
    agent = tooled(journal)
    asyncio.run(drive(agent, mode))
    entries = journal.entries()
    assert [e["kind"] for e in entries] == [
        "run_start", "input", "model_request", "model_response", "tool_call", "tool_result",
        "model_request", "model_response", "run_end", "session_snapshot",
    ]
    assert [e["seq"] for e in entries] == list(range(1, 11))
    assert len({e["run_id"] for e in entries}) == 1 and {e["session_id"] for e in entries} == {agent.session.id}
    request, response = entries[2], entries[3]
    assert request["model_call_id"] == response["model_call_id"] != entries[6]["model_call_id"]
    assert request["tools"] == ["lookup"] and request["context_entries"] == 1
    assert response["tool_calls"] == [{"id": "c1", "name": "lookup", "args": {}}]
    assert isinstance(response["latency_ms"], int)
    call, result = entries[4], entries[5]
    assert call["call_id"] == result["call_id"] == "c1" and result["result"] == {"rows": 3}
    assert result["latency_ms"] >= 0 and entries[7]["message"] == "done"
    assert entries[8]["outcome"] == "completed" and json.loads(json.dumps(entries)) == entries
    assert agent.model.journal is None  # handed back after the run


def test_off_by_default_and_the_process_switch_covers_plain_model_calls():
    model = scripted([], "one", "two", "three")
    _runner.invoke(model, "a", automem=False)
    assert current() is None
    journal = synaptic.persist(MemoryStore(), chunks=True)
    try:
        async def run():
            _runner.invoke(model, "sync", automem=False)
            await _runner.ainvoke(model, "async", automem=False)
            async for _ in _runner.astream(model, "stream", automem=False):
                pass

        asyncio.run(run())
    finally:
        assert synaptic.persist(None) is None
    requests = journal.entries(kind="model_request")
    assert [(e["operation"], e["prompt"]) for e in requests] == [
        ("invoke", "sync"), ("ainvoke", "async"), ("astream", "stream"),
    ]
    assert [e["message"] for e in journal.entries(kind="model_response")] == ["two", "three", "done"]
    assert [e["text"] for e in journal.entries(kind="model_chunk")] == ["three", "done"]
    assert journal.entries(kind="model_response")[1]["first_chunk_ms"] is not None
    _runner.invoke(scripted([], "after"), "x", automem=False)
    assert len(journal.entries(kind="model_request")) == 3


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_failures_and_retries_are_recorded(mode):
    journal = Journal(MemoryStore())
    model, state = scripted([], "unused"), {"n": 0}

    def flaky_invoke(**kwargs):
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("dropped")
        return ResponseMem("answer", None, input_tokens=5, output_tokens=7, reasoning_tokens=2)

    async def flaky_stream(**kwargs):
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("dropped")
        yield ResponseChunk("answer")
        yield ResponseChunk("answer", is_final=True, input_tokens=5, output_tokens=7, reasoning_tokens=2)

    model.llm.invoke, model.llm.astream = flaky_invoke, flaky_stream
    agent = Agent(model, journal=journal, retry=RetryPolicy(retries=3, delay=0))
    asyncio.run(drive(agent, mode))
    assert kinds(journal, kind=["model_error", "retry", "model_response"]) == [
        "model_error", "retry", "model_error", "retry", "model_response",
    ]
    error = journal.entries(kind="model_error")[0]
    assert (error["error"], error["detail"]) == ("ConnectionError", "dropped")
    assert [e["attempt"] for e in journal.entries(kind="retry")] == [1, 2]
    totals = journal.usage()
    assert (totals["model_calls"], totals["model_errors"], totals["retries"]) == (1, 2, 2)
    assert (totals["input_tokens"], totals["output_tokens"], totals["reasoning_tokens"]) == (5, 7, 2)


def test_a_cut_stream_records_the_partial_text_and_a_failed_run():
    journal = Journal(MemoryStore())
    model = scripted([], "unused")

    async def cut(**kwargs):
        yield ResponseChunk("par")
        raise ConnectionError("cut mid-reply")

    model.llm.astream = cut
    agent = Agent(model, journal=journal)
    with pytest.raises(ConnectionError):
        asyncio.run(agent.arun("go"))
    error = journal.entries(kind="model_error")[0]
    assert error["partial"] == "par" and error["error"] == "ConnectionError"
    end = journal.entries(kind="run_end")[0]
    assert (end["outcome"], end["error"], end["detail"]) == ("failed", "ConnectionError", "cut mid-reply")


@pytest.mark.parametrize("mode", ["raise", "return"])
def test_tool_failures_and_denials_are_recorded(mode):
    def boom():
        raise LookupError("boom")

    journal = Journal(MemoryStore())
    tools = [make_tool("boom", boom), make_tool("guarded", lambda: "x")]
    calls = [ToolCall("guarded", {}, id="g"), ToolCall("boom", {}, id="b")]
    agent = Agent(scripted(tools, calls, "after"), tools=tools, journal=journal, tool_errors=mode,
                  permission=lambda name, args: name != "guarded")
    if mode == "raise":
        with pytest.raises(LookupError):
            agent.run("go")
    else:
        agent.run("go")
    tool_entries = [(e["kind"], e["call_id"], e.get("error")) for e in journal.entries() if e["kind"].startswith("tool")]
    assert tool_entries == [
        ("tool_error", "g", "Permission denied"),
        ("tool_call", "b", None),
        ("tool_error", "b", "LookupError: boom"),
    ]
    assert journal.entries(kind="run_end")[0]["outcome"] == ("failed" if mode == "raise" else "completed")


def test_extension_events_final_results_and_handoffs_are_recorded():
    journal = Journal(MemoryStore())
    model = scripted(
        [],
        [ToolCall("load_skill", {"name": "s1"}, id="l")],
        [ToolCall("todo_update", {"id": "s1:1", "status": "done"}, id="u")],
        [ToolCall("final_answer", {"title": "T"}, id="f")],
    )
    other = scripted([], "unused")
    other.model = "second"
    skills = Skills([Skill("s1", "Skill one", todos=[Todo("step", required=True)])])
    agent = Agent(model, journal=journal, extensions=[Todos(), skills, FinalAnswer(Draft)])
    agent.on("skill_loaded", lambda name: None)
    agent.run("go")
    events = [(e["name"], e["args"][0] if isinstance(e["args"][0], str) else e["args"][0]["id"])
              for e in journal.entries(kind="event")]
    assert events == [("todo_added", "s1:1"), ("skill_loaded", "s1"), ("todo_updated", "s1:1")]
    final = journal.entries(kind="final")[0]
    assert (final["name"], final["output"]) == ("final_answer", {"title": "T"})
    snapshot = journal.entries(kind="session_snapshot")[0]["session"]
    assert snapshot["extensions"]["skills"] == {"loaded": ["s1"]}


def test_a_saved_session_resumes_from_the_journal(tmp_path):
    path = tmp_path / "runs.db"
    journal = synaptic.persist(path)
    try:
        first = tooled()
        first.run("go")
        session_id = first.session.id
        journal.close()
        journal = synaptic.persist(path)
        restored = journal.session(session_id)
        assert isinstance(restored, Session) and restored.id == session_id
        assert [m.message for m in restored.history.entries] == ["go", "", "done"]
        follow = Agent(scripted([], "more"), session=restored)
        assert follow.run("and then?").message == "more"
        assert journal.session("unknown") is None
        summaries = journal.runs(session_id=session_id)
        assert [s["outcome"] for s in summaries] == ["completed", "completed"]
        assert summaries[0]["tool_calls"] == 1 and summaries[0]["model_calls"] == 2
    finally:
        synaptic.persist(None)
        journal.close()


@pytest.mark.parametrize("name", ["runs.jsonl", "runs.db"])
def test_file_stores_keep_entries_across_reopen_and_filter(tmp_path, name):
    path = tmp_path / "nested" / name
    with Journal(path) as journal:
        assert isinstance(journal.store, JSONLStore if name.endswith("jsonl") else SQLiteStore)
        tooled(journal).run("go")
        written = journal.entries()
    with Journal(path) as reopened:
        assert reopened.entries() == written and len(written) == 10
        assert kinds(reopened, kind=["tool_call", "tool_result"]) == ["tool_call", "tool_result"]
        assert kinds(reopened, call_id="c1") == ["tool_call", "tool_result"]
        assert reopened.entries(session_id="nobody") == []
        assert usage(reopened.entries())["tool_calls"] == 1 and len(runs(written)) == 1


def test_secrets_are_redacted_and_nothing_is_truncated():
    long_text = "x" * 5000
    journal = Journal(MemoryStore(), secrets=["sk-live-123"], context="full",
                      redact=lambda entry: {**entry, "site": "eu"})
    tool = make_tool("fetch", lambda **kw: {"api_key": "sk-live-123", "body": long_text + " sk-live-123"})
    agent = Agent(scripted([tool], [ToolCall("fetch", {"authorization": "Bearer z"}, id="c")], "done"),
                  tools=[tool], journal=journal)
    agent.run("use sk-live-123")
    text = json.dumps(journal.entries())
    assert "sk-live-123" not in text and "Bearer z" not in text
    result = journal.entries(kind="tool_result")[0]
    assert result["result"]["api_key"] == "[redacted]" and result["result"]["body"].startswith(long_text)
    assert journal.entries(kind="tool_call")[0]["args"] == {"authorization": "[redacted]"}
    assert all(entry["site"] == "eu" for entry in journal.entries())
    context = journal.entries(kind="model_request")[1]["context"]
    assert [m["role"] for m in context] == ["user", "assistant"] and context[0]["message"] == "use [redacted]"


def test_metadata_only_mode_keeps_numbers_and_drops_content():
    journal = Journal(MemoryStore(), payloads=False)
    tooled(journal).run("private prompt")
    text = json.dumps(journal.entries())
    assert "private prompt" not in text and "rows" not in text and "done" not in text
    response = journal.entries(kind="model_response")[0]
    assert "latency_ms" in response and "message" not in response
    assert journal.entries(kind="tool_result")[0]["name"] == "lookup"
    with pytest.raises(ValueError, match="context"):
        Journal(MemoryStore(), context="everything")


def test_a_failing_store_warns_by_default_and_fails_the_run_when_strict():
    class Broken:
        def append(self, entry):
            raise OSError("disk full")

        def read(self, **filters):
            return []

        def close(self):
            pass

    lenient = Journal(Broken())
    with pytest.warns(RuntimeWarning, match="Journal write failed: OSError"):
        assert tooled(lenient).run("go").message == "done"
    assert lenient.failures == 10
    with pytest.raises(JournalError, match="OSError"):
        tooled(Journal(Broken(), strict=True)).run("go")


def test_scoped_journals_do_not_mix_and_mcp_events_are_mirrored():
    one, two = Journal(MemoryStore()), Journal(MemoryStore())

    async def run(journal, prompt):
        with journal.scope():
            await asyncio.sleep(0)
            await tooled().arun(prompt)
            _bus.emit({"type": "mcp.connect", "server": prompt})

    async def both():
        await asyncio.gather(run(one, "first"), run(two, "second"))

    asyncio.run(both())
    assert [e["prompt"] for e in one.entries(kind="input")] == ["first"]
    assert [e["prompt"] for e in two.entries(kind="input")] == ["second"]
    assert [e["server"] for e in one.entries(kind="mcp_connect")] == ["first"]
    assert current() is None


def test_labels_and_subagent_runs_are_linked():
    journal = Journal(MemoryStore())
    worker = Agent(scripted([], "researched"))
    tool = worker.as_tool("research", "Research", sync=True)
    lead = Agent(scripted([tool], [ToolCall("research", {"task": "t"}, id="d1")], "final"), tools=[tool])
    with journal.scope(), _bus.current().scope(stage="draft"):
        lead.run("go")
    entries = journal.entries()
    assert {e["stage"] for e in entries} == {"draft"} and len({e["run_id"] for e in entries}) == 1
    assert {e["session_id"] for e in entries} == {lead.session.id, worker.session.id}
    inner = [e for e in entries if e["session_id"] == worker.session.id]
    assert {e["call_id"] for e in inner} == {"d1"}  # every delegate entry names the delegating call
    assert [e["kind"] for e in entries].count("run_start") == 2
