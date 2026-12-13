"""Hub recovery against a real stdio MCP server; local subprocesses only.

Regressions for the production-readiness review: recovery after a server fails,
backoff, request timeouts, catalog staleness and secret handling.
"""

import asyncio
import socket
import sys
import traceback
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from synaptic.mcp import HttpMCPServer, MCPHub, MCPTimeoutError, MCPTransportError, StdioMCPServer

FIXTURE = Path(__file__).parent / "fixtures" / "hub_server.py"


def hub_for(state, **options):
    options.setdefault("reconnect_backoff", 0.05)
    options.setdefault("connect_timeout", 5.0)
    server = StdioMCPServer("srv", sys.executable, [str(FIXTURE), str(state)])
    return MCPHub([server], **options)


def starts(state):
    return len((state / "starts").read_text().split())


async def call(hub, tool, **arguments):
    result = await hub.registry.all()[f"srv__{tool}"].run(**arguments)
    return result["content"][0]["text"]


async def kill(hub):
    with pytest.raises(MCPTransportError):
        await call(hub, "die")
    await asyncio.sleep(0.1)  # past the backoff


def test_a_server_that_failed_to_start_can_be_loaded_once_it_recovers(tmp_path):
    async def run():
        (tmp_path / "crash").touch()
        hub = hub_for(tmp_path)
        try:
            for _ in range(2):
                with pytest.raises(MCPTransportError, match="failed to start"):
                    await hub.load_server("srv")
                await asyncio.sleep(0.1)
            (tmp_path / "crash").unlink()
            assert "srv__echo" in await hub.load_server("srv")
            assert await call(hub, "echo", text="hi") == "hi"
        finally:
            await hub.close()

    asyncio.run(run())


def test_refresh_reconnects_a_server_that_died_after_loading(tmp_path):
    async def run():
        hub = hub_for(tmp_path)
        try:
            await hub.load_server("srv")
            await kill(hub)
            assert "srv__echo" in await hub.load_server("srv", refresh=True)
        finally:
            await hub.close()

    asyncio.run(run())


def test_backoff_covers_a_crash_looping_server(tmp_path):
    async def run():
        hub = hub_for(tmp_path, reconnect_backoff=30.0)
        try:
            await hub.load_server("srv")
            (tmp_path / "crash").touch()
            with pytest.raises(MCPTransportError):
                await call(hub, "die")
            hub.runtime.failures.clear()  # let exactly one reconnect attempt through
            before, errors = starts(tmp_path), []
            for _ in range(6):
                with pytest.raises(ConnectionError) as caught:
                    await call(hub, "echo", text="x")
                errors.append(str(caught.value))
            assert starts(tmp_path) == before + 1
            assert "failed to start" in errors[0] and all("backoff" in e for e in errors[1:])
        finally:
            (tmp_path / "crash").unlink()
            await hub.close()

    asyncio.run(run())


def test_a_slow_call_times_out_alone_and_keeps_the_connection(tmp_path):
    async def run():
        hub = hub_for(tmp_path, request_timeout=0.5)
        try:
            await hub.load_server("srv")
            before = await call(hub, "pid")
            slow, quick = await asyncio.gather(
                call(hub, "nap", seconds=3), call(hub, "nap", seconds=0.2), return_exceptions=True
            )
            assert isinstance(slow, MCPTimeoutError) and slow.dispatched is True
            assert quick == "woke"
            assert await call(hub, "pid") == before and starts(tmp_path) == 1
        finally:
            await hub.close()

    asyncio.run(run())


def test_concurrent_calls_share_one_reconnect(tmp_path):
    async def run():
        hub = hub_for(tmp_path)
        try:
            await hub.load_server("srv")
            await kill(hub)
            results = await asyncio.gather(
                *(call(hub, "echo", text=str(i)) for i in range(4)), return_exceptions=True
            )
            assert results == ["0", "1", "2", "3"] and starts(tmp_path) == 2
        finally:
            await hub.close()

    asyncio.run(run())


def test_waiting_for_a_slot_has_its_own_deadline_and_error(tmp_path):
    async def run():
        hub = hub_for(tmp_path, concurrency=1, timeout=0.6)
        try:
            await hub.load_server("srv")
            # Two 0.4s calls through one slot: 0.8s in total, each within its own 0.6s.
            assert await asyncio.gather(
                call(hub, "nap", seconds=0.4), call(hub, "nap", seconds=0.4)
            ) == ["woke", "woke"]
            await hub.runtime.slots.acquire()
            try:
                with pytest.raises(MCPTimeoutError, match="nothing was sent") as caught:
                    await call(hub, "echo", text="x")
                assert caught.value.dispatched is False
            finally:
                hub.runtime.slots.release()
            with pytest.raises(MCPTimeoutError, match="outcome is unknown") as caught:
                await call(hub, "nap", seconds=3)
            assert caught.value.dispatched is True
        finally:
            await hub.close()

    asyncio.run(run())


def test_catalog_follows_a_server_that_restarts_with_different_tools(tmp_path):
    async def run():
        hub = hub_for(tmp_path)
        try:
            names = await hub.load_server("srv")
            assert "srv__legacy" in names and "srv__extra" not in names
            (tmp_path / "extra").touch()
            await kill(hub)
            assert await call(hub, "echo", text="back") == "back"
            current = set(hub.registry.all())
            assert "srv__extra" in current and "srv__legacy" not in current
            assert set(hub.loaded["srv"]) == {n for n in current if n.startswith("srv__")}
        finally:
            await hub.close()

    asyncio.run(run())


def test_routing_tool_refreshes_an_already_loaded_server(tmp_path):
    async def run():
        hub = hub_for(tmp_path)
        try:
            load = next(tool for tool in hub.enable_routing() if tool.name == "mcp_load_server")
            assert "srv__legacy" in (await load.run(name="srv"))["tools"]
            (tmp_path / "extra").touch()
            await hub.disconnect_server("srv")
            assert "srv__extra" in (await load.run(name="srv"))["tools"]
        finally:
            await hub.close()

    asyncio.run(run())


def test_startup_failure_does_not_expose_url_credentials():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = HttpMCPServer(
        "web", f"http://user:PASSWORD@127.0.0.1:{port}/mcp?api_key=SUPERSECRET", {"Authorization": "Bearer TOKEN"}
    )
    assert "TOKEN" not in repr(server)
    assert "SECRET" not in repr(StdioMCPServer("s", "cmd", env={"KEY": "SECRET"}))

    async def run():
        hub = MCPHub([server], connect_timeout=3.0)
        try:
            with pytest.raises(MCPTransportError) as caught:
                await hub.load_server("web")
            return "".join(traceback.format_exception(caught.value))
        finally:
            await hub.close()

    text = asyncio.run(run())
    assert "failed to start" in text
    assert not any(secret in text for secret in ("SUPERSECRET", "PASSWORD", "TOKEN"))


def test_an_idle_server_whose_close_fails_does_not_block_other_servers(tmp_path):
    async def run():
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        servers = [
            StdioMCPServer(name, sys.executable, [str(FIXTURE), str(tmp_path / name)]) for name in "ab"
        ]
        hub = MCPHub(servers, idle_timeout=0.05, connect_timeout=5.0)
        try:
            await hub.load_server("a")
            real_close, attempts = hub.sessions["a"].close, []

            async def stuck():
                attempts.append(1)
                raise TimeoutError("MCP shutdown timed out; owner remains quarantined")

            hub.sessions["a"].close = stuck
            await asyncio.sleep(0.1)
            for _ in range(3):
                assert "b__echo" in await hub.load_server("b", refresh=True)
            assert len(attempts) == 1 and "a" not in hub.runtime.connected
            hub.sessions["a"].close = real_close
        finally:
            await hub.close()

    asyncio.run(run())


def test_removing_an_unknown_server_is_a_value_error():
    async def run():
        hub = MCPHub([])
        with pytest.raises(ValueError, match="Unknown MCP server"):
            await hub.remove_server("nope")

    asyncio.run(run())


def test_failed_start_frees_its_connection_slot_and_overlapping_drains_hold_the_flag(tmp_path):
    async def run():
        (tmp_path / "crash").touch()
        hub = hub_for(tmp_path)
        try:
            with pytest.raises(MCPTransportError):
                await hub.load_server("srv")
            assert "srv" not in hub.runtime.connected
            (tmp_path / "crash").unlink()
            await asyncio.sleep(0.1)
            await hub.load_server("srv")
            first = asyncio.create_task(hub.disconnect_server("srv"))
            second = asyncio.create_task(hub.disconnect_server("srv"))
            await first
            assert second.done() or "srv" in hub.runtime.draining
            await second
            assert "srv" not in hub.runtime.draining
        finally:
            await hub.close()

    asyncio.run(run())
