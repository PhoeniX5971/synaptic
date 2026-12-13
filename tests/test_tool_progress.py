"""Tool progress is delivered live, in order, and before the tool's result."""

import asyncio
import sys
import threading

import pytest

from synaptic import Agent, Tool, ToolCall, progress
from synaptic.run.scheduling import ThreadScheduler
from synaptic.core.invocation import LocalExecutor
from tests.test_tool_errors_and_guards import drive, scripted

MODES = ["sync", "async", "stream"]


def tool(name, function, properties=None, **metadata):
    declaration = {"name": name, "description": "",
                   "parameters": {"type": "object", "properties": properties or {}}}
    return Tool(name, declaration, function, add_to_registry=False, metadata=metadata or None)


def watch(agent):
    seen = []
    agent.on("tool_progress", lambda call, report: seen.append(("progress", call.id, report)))
    agent.on("tool_end", lambda call, result: seen.append(("end", call.id, result.get("result"))))
    return seen


@pytest.mark.parametrize("mode", MODES)
def test_reports_arrive_in_order_before_the_result(mode):
    def work():
        assert progress(0.25, "reading") and progress(2, partial="chunk") and progress(message="almost")
        return "ok"

    worker = tool("work", work)
    agent = Agent(scripted([worker], [ToolCall("work", {}, id="c1")], "done"), tools=[worker])
    seen = watch(agent)
    asyncio.run(drive(agent, mode))
    base = {"call_id": "c1", "name": "work"}
    assert seen == [
        ("progress", "c1", {**base, "fraction": 0.25, "message": "reading", "partial": None}),
        ("progress", "c1", {**base, "fraction": 1.0, "message": None, "partial": "chunk"}),
        ("progress", "c1", {**base, "fraction": None, "message": "almost", "partial": None}),
        ("end", "c1", "ok"),
    ]
    assert progress(0.5) is False  # Outside a tool call there is nobody to tell.


def test_async_tools_report_while_they_run_and_parallel_calls_interleave():
    gates = {"a": asyncio.Event, "b": asyncio.Event}

    async def scenario():
        turn = {name: make() for name, make in gates.items()}
        seen_live = []

        async def step(name: str):
            progress(0.5, f"{name} half")
            await turn[name].wait()  # Still running: the first report must already be out.
            progress(1.0, f"{name} done")
            return name

        stepper = tool("step", step, {"name": {"type": "string"}}, parallel=True)
        calls = [ToolCall("step", {"name": "a"}, id="a"), ToolCall("step", {"name": "b"}, id="b")]
        agent = Agent(scripted([stepper], calls, "done"), tools=[stepper], max_parallel_tools=2)
        seen = watch(agent)

        async def release():
            while len(seen) < 2:
                await asyncio.sleep(0)
            seen_live.extend(seen)
            turn["b"].set()
            while len(seen) < 3:
                await asyncio.sleep(0)
            turn["a"].set()

        await asyncio.gather(agent.arun("go"), release())
        return seen, seen_live

    seen, live = asyncio.run(scenario())
    assert [(kind, call) for kind, call, _ in live] == [("progress", "a"), ("progress", "b")]
    order = [(kind, call, detail.get("message") if kind == "progress" else detail) for kind, call, detail in seen]
    assert order == [("progress", "a", "a half"), ("progress", "b", "b half"), ("progress", "b", "b done"),
                     ("progress", "a", "a done"), ("end", "a", "a"), ("end", "b", "b")]


def test_sync_tools_on_worker_threads_report_through_the_event_loop():
    threads = []

    def work():
        threads.append(threading.current_thread().name)
        for part in ("one", "two", "three"):
            progress(partial=part)
        return "ok"

    async def scenario():
        scheduler = ThreadScheduler(1)
        worker = tool("work", work)
        agent = Agent(scripted([worker], [ToolCall("work", {}, id="c1")], "done"), tools=[worker],
                      executor=LocalExecutor(scheduler))
        seen = watch(agent)
        handler_threads = []
        agent.on("tool_progress", lambda call, report: handler_threads.append(threading.current_thread().name))
        await agent.arun("go")
        return seen, handler_threads

    seen, handler_threads = asyncio.run(scenario())
    assert threads[0].startswith("synaptic") and set(handler_threads) == {"MainThread"}
    assert [d["partial"] for kind, _, d in seen[:-1]] == ["one", "two", "three"] and seen[-1][0] == "end"


def test_reports_made_before_a_tool_fails_are_still_delivered():
    def work():
        progress(0.1, "started")
        raise LookupError("boom")

    worker = tool("work", work)
    agent = Agent(scripted([worker], [ToolCall("work", {}, id="c1")], "done"), tools=[worker],
                  tool_errors="return")
    seen = watch(agent)
    asyncio.run(agent.arun("go"))
    assert [kind for kind, _, _ in seen] == ["progress", "end"]


def test_mcp_progress_notifications_become_tool_progress(tmp_path):
    pytest.importorskip("mcp")
    from pathlib import Path
    from synaptic.mcp import MCPHub, StdioMCPServer

    fixture = Path(__file__).parent / "fixtures" / "hub_server.py"

    async def scenario():
        hub = MCPHub([StdioMCPServer("srv", sys.executable, [str(fixture), str(tmp_path)])], connect_timeout=5.0)
        try:
            await hub.load_server("srv")
            tools = list(hub.registry.all().values())
            agent = Agent(scripted(tools, [ToolCall("srv__count", {"steps": 3}, id="c1")], "done"), tools=tools)
            seen = watch(agent)
            await agent.arun("go")
            return seen
        finally:
            await hub.close()

    seen = asyncio.run(scenario())
    reports = [(round(d["fraction"], 2), d["message"]) for kind, _, d in seen if kind == "progress"]
    assert reports == [(0.33, "step 1"), (0.67, "step 2"), (1.0, "step 3")] and seen[-1][0] == "end"
