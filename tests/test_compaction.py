"""Summarizing compaction: safe cuts, one stable summary, folding, fallback and events."""

import asyncio
import json
from datetime import datetime, timezone

import pytest

from synaptic import (Agent, Compaction, CompactionPolicy, Compactor, History, Journal, ResponseMem, Session,
                      SummaryFormat, Tool, ToolCall, UserMem)
from synaptic.compaction._cut import choose, settled
from synaptic.journal import MemoryStore
from tests.test_tool_errors_and_guards import drive, scripted

TS = datetime(2026, 1, 1, tzinfo=timezone.utc)
SIZE = lambda memory: 100  # noqa: E731 - every memory costs the same, so cuts are easy to read
POLICY = CompactionPolicy(trigger_tokens=1000, keep_tokens=300, count_tokens=SIZE, min_gain_tokens=100)


def user(text):
    return UserMem(text, TS)


def reply(text="", calls=0, done=True, **extensions):
    made = [ToolCall("lookup", {"n": i}, id=f"{text}-{i}") for i in range(calls)]
    results = [{"name": "lookup", "call_id": c.id, "result": f"r{c.id}"} for c in made] if done else []
    return ResponseMem(text, TS, tool_calls=made, tool_results=results, extensions=extensions)


def conversation(turns):
    entries = []
    for index in range(turns):
        entries += [user(f"q{index}"), reply(f"t{index}", calls=2), reply(f"a{index}")]
    return History(entries, size=10_000)


class Fake:
    """Deterministic summarizer that records what it was asked."""

    model = "fake-summarizer"

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def summarize(self, transcript, previous, *, max_tokens, focus=None):
        self.calls.append({"transcript": transcript, "previous": previous, "focus": focus})
        if self.fail:
            raise TimeoutError("summarizer unavailable")
        return f"summary {len(self.calls)} of {transcript.count('[user]')} user turns" + (
            f" after ({previous})" if previous else "")


def test_a_tool_calls_stay_with_their_results_and_unsettled_turns_are_kept():
    for history in (conversation(6), History([user("go"), reply("big", calls=50), user("next"), reply("x")], size=99)):
        Compactor(Fake(), POLICY).compact(history, force=True)
        for memory in history.entries:
            assert settled(memory) and len(getattr(memory, "tool_results", [])) == len(getattr(memory, "tool_calls", []))

    waiting = [user("a"), reply("b", calls=1), reply("c", calls=1, done=False), user("d"), reply("e"), user("f")]
    assert choose(waiting, 0, POLICY) == 2  # Never past the response still waiting for a result.
    paused = [user("a"), reply("b", calls=1, paused={"call_id": "b-0"}), user("d"), reply("e"), user("f")]
    assert choose(paused, 0, POLICY) == 1


def test_b_the_same_history_gives_the_same_cut_summary_and_record():
    outcomes = []
    for _ in range(2):
        history = conversation(6)
        record = Compactor(Fake(), POLICY).compact(history)
        outcomes.append((record, [(m.role, m.message) for m in history.entries], history.entries[0].created))
    assert outcomes[0] == outcomes[1]
    record, entries, _ = outcomes[0]
    assert (record.kind, record.covered, record.model, record.error) == ("summary", 15, "fake-summarizer", None)
    assert record.tokens_before == 1800 and record.tokens_after == 400 and len(record.removed) == 15
    # The kept part starts at a user turn and is the newest three memories.
    assert entries[1:] == [("user", "q5"), ("assistant", "t5"), ("assistant", "a5")]
    assert entries[0][1].startswith(SummaryFormat().prefix) and "<summary>\nsummary 1 of 5 user turns\n</summary>" in entries[0][1]


def test_c_and_d_one_summary_is_reused_until_the_trigger_then_folded():
    history, fake = conversation(6), Fake()
    compactor = Compactor(fake, POLICY)
    compactor.compact(history)
    first = json.dumps(history.to_dict()["entries"][0])
    history.add(user("q6"))
    history.add(reply("a6"))
    assert compactor.compact(history) is None and len(fake.calls) == 1
    assert json.dumps(history.to_dict()["entries"][0]) == first  # Byte-identical: the cached prefix holds.

    for index in range(7, 10):
        history.add(user(f"q{index}"))
        history.add(reply(f"a{index}"))
    record = compactor.compact(history)
    assert record is not None and fake.calls[1]["previous"] == "summary 1 of 5 user turns"
    assert "summary" not in fake.calls[1]["transcript"]  # The old summary is folded, not transcribed.
    summaries = [m for m in history.entries if compactor.format.is_summary(m)]
    assert len(summaries) == 1 and summaries[0] is history.entries[0]
    assert "after (summary 1 of 5 user turns)" in summaries[0].message


def test_e_a_failing_summarizer_truncates_and_keeps_the_earlier_summary():
    history = conversation(6)
    Compactor(Fake(), POLICY).compact(history)
    kept = history.entries[0]
    for index in range(6, 10):
        history.add(user(f"q{index}"))
        history.add(reply(f"a{index}"))
    record = Compactor(Fake(fail=True), POLICY).compact(history)
    assert (record.kind, record.error) == ("truncated", "TimeoutError: summarizer unavailable")
    assert history.entries[0] is kept and record.summary == "summary 1 of 5 user turns"
    assert [m.message for m in history.entries[1:]] == ["q9", "a9"] and record.model is None

    async def empty(transcript, previous, *, max_tokens, focus=None):
        return "  "

    fresh = conversation(6)
    assert Compactor(empty, POLICY).compact(fresh, force=True).error.startswith("RuntimeError")  # async in sync
    fresh = conversation(6)
    assert "no text" in asyncio.run(Compactor(empty, POLICY).acompact(fresh, force=True)).error
    assert [m.message for m in fresh.entries] == ["q5", "t5", "a5"]


def test_long_spans_are_summarized_in_chunks_that_fold_and_results_are_clipped():
    policy = CompactionPolicy(trigger_tokens=1000, keep_tokens=300, count_tokens=SIZE, chunk_tokens=120,
                              result_clip_tokens=5)
    history, fake = conversation(6), Fake()
    history.entries[1].tool_results[0]["result"] = "x" * 500
    record = Compactor(fake, policy).compact(history, focus="the lookups")
    assert len(fake.calls) >= 2 and all(len(call["transcript"]) <= 120 * 4 + 80 for call in fake.calls)
    assert fake.calls[0]["previous"] is None and fake.calls[1]["previous"].startswith("summary 1 of ")
    assert record.summary.startswith(f"summary {len(fake.calls)} of ")
    assert "more characters not shown" in fake.calls[0]["transcript"] + fake.calls[1]["transcript"]
    assert {call["focus"] for call in fake.calls} == {"the lookups"} and record.focus == "the lookups"


def test_provider_token_counts_drive_the_trigger_until_a_compaction_makes_them_stale():
    policy = CompactionPolicy(trigger_tokens=1000, keep_tokens=300, count_tokens=SIZE)
    history = History([user("q0"), reply("a0"), user("q1"), reply("a1"), user("q2"), reply("a2")], size=99)
    assert policy.total(history.entries) == 600
    history.entries[-1].input_tokens, history.entries[-1].output_tokens = 5000, 200
    history.add(user("q3"))
    assert policy.total(history.entries) == 5300  # the provider's count, plus what came after
    record = Compactor(Fake(), policy).compact(history)
    assert record.tokens_before == 5300 and record.tokens_after == 400
    restored = History.from_dict(json.loads(json.dumps(history.to_dict())))
    assert policy.total(restored.entries) == 400  # The stale mark survives saving.


def work_tool(log):
    declaration = {"name": "lookup", "description": "", "parameters": {"type": "object", "properties": {}}}
    return Tool("lookup", declaration, lambda: log.append("tool") or "found", add_to_registry=False)


def compacting_agent(fake, events, **options):
    log = []
    tool = work_tool(log)
    session = Session(history=conversation(4))  # 1200 tokens: over the trigger before the run starts
    model = scripted([tool], [ToolCall("lookup", {}, id="c1")], "done")
    extension = Compaction(fake, POLICY, **options)
    agent = Agent(model, tools=[tool], session=session, extensions=[extension])
    for name in ("compaction_start", "compaction_end", "compaction_failed", "tool_start", "tool_end", "step_end"):
        agent.on(name, lambda *args, name=name: events.append((name, args)))
    return agent, extension


@pytest.mark.parametrize("mode", ["sync", "async", "stream"])
def test_f_an_agent_compacts_at_a_turn_boundary_with_events_in_order(mode):
    events, records, journal = [], [], Journal(MemoryStore())
    agent, extension = compacting_agent(Fake(), events, on_record=records.append)
    agent.journal = journal
    final = asyncio.run(drive(agent, mode, prompt="q4"))
    assert final.message == "done"
    names = [name for name, _ in events]
    assert names[:2] == ["compaction_start", "compaction_end"] and names.count("compaction_start") == 1
    assert names.index("compaction_end") < names.index("tool_start")  # Not while a tool batch runs.
    start, record = events[0][1][0], events[1][1][0]
    assert start == {"history_tokens": 1300, "trigger_tokens": 1000, "manual": False}
    assert records == [record] and record.kind == "summary" and len(record.removed) == record.covered
    assert agent.session.extensions["compaction"] == {"tokens_after": record.tokens_after, "count": 1}
    assert journal.entries(kind="compaction")[0]["compaction_id"] == record.id
    entries = agent.session.history.entries
    assert extension.compactor.format.is_summary(entries[0]) and entries[-1].message == "done"
    assert [m.message for m in entries if type(m) is UserMem][1:] == ["q4"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_failed_summary_does_not_fail_the_run(mode):
    events = []
    agent, _ = compacting_agent(Fake(fail=True), events)
    assert asyncio.run(drive(agent, mode, prompt="q4")).message == "done"
    failed = [args[0] for name, args in events if name == "compaction_failed"]
    assert len(failed) == 1 and failed[0].kind == "truncated" and "TimeoutError" in failed[0].error
    assert not [name for name, _ in events if name == "compaction_end"]


def test_manual_compaction_with_a_focus_and_no_thrashing_when_nothing_shrinks():
    events, fake = [], Fake()
    agent, extension = compacting_agent(fake, events)
    extension.compact(focus="open questions")
    assert fake.calls[0]["focus"] == "open questions" and events[0][1][0]["manual"] is True
    asyncio.run(agent.arun("q4"))
    assert len(fake.calls) == 1  # Below the trigger now, so the run did not compact again.

    # A history that is still over the trigger after compacting waits for real growth.
    huge = CompactionPolicy(trigger_tokens=350, keep_tokens=300, count_tokens=SIZE, min_gain_tokens=250)
    fake = Fake()
    extension = Compaction(fake, huge)
    session = Session(history=conversation(3))
    agent = Agent(scripted([], "one", "two", "three"), session=session, extensions=[extension])
    for prompt in ("a", "b", "c"):
        agent.run(prompt)
    assert len(fake.calls) == 2  # turn "a" compacts; "b" has not grown enough; "c" has.


def test_the_agents_own_model_cannot_be_the_summarizer():
    model = scripted([], "done")
    with pytest.raises(ValueError, match="own Model"):
        Agent(model, extensions=[Compaction(model, POLICY)])


def test_a_model_as_summarizer_is_called_without_its_own_conversation():
    seen = {}
    summarizer = scripted([], "the summary")
    summarizer.instructions = "You are a pirate."
    summarizer.history = History([user("unrelated")], size=99)
    original = summarizer.llm.invoke

    def spy(**kwargs):
        seen.update(prompt=kwargs.get("prompt"), instructions=summarizer.instructions,
                    history=len(summarizer.history.entries))
        return original(**kwargs)

    summarizer.llm.invoke = spy
    history = conversation(6)
    record = Compactor(summarizer, POLICY).compact(history, focus="names")
    assert record.kind == "summary" and record.summary == "the summary"
    assert seen["instructions"] == "" and seen["history"] == 0
    assert "<transcript>" in seen["prompt"] and "Pay particular attention to: names" in seen["prompt"]
    assert summarizer.instructions == "You are a pirate." and len(summarizer.history.entries) == 1


def test_an_empty_history_has_nothing_to_compact():
    compactor, history = Compactor(Fake(), CompactionPolicy()), History()
    assert compactor.pending(history) == 0 and choose([], 0, CompactionPolicy()) == 0
    compactor.compact(history)
    assert history.entries == []
