"""MCP session API: explicit connection ownership and atomic catalog refresh."""

import asyncio
import copy
import time
from typing import Any, Optional

from ..core import progress as _progress
from ..logging import _bus
from ._connection import Connection, ConnectionState
from ._discovery import DiscoveryLimits, discover, list_all
from .errors import MCPTimeoutError, MCPTransportError, classify_error
from .results import json_value
from .servers import MCPServer


class MCPSession(Connection):
    def __init__(
        self,
        server: MCPServer,
        *,
        discovery_limits: DiscoveryLimits | None = None,
        **connection_options,
    ) -> None:
        super().__init__(server, **connection_options)
        self.discovery_limits = discovery_limits or DiscoveryLimits()
        self._tools: list[Any] | None = None
        self._catalog_lock = asyncio.Lock()

    async def list_tools(self, refresh: bool = False) -> list[Any]:
        """Discover every page; errors retain the prior catalog without partial publication.

        Limits bound decoded catalog bytes/counts and elapsed discovery time. SDK
        transport buffering is not a wire-level memory limit. Returned snapshots
        are deep copies so callers cannot mutate the cached schema definitions.
        """
        async with asyncio.timeout(self.discovery_limits.timeout):
            async with self._catalog_lock:
                await self.connect()
                if self._tools is None or refresh:
                    session = self.session
                    tools = await discover(session, self.discovery_limits)
                    if self.session is not session:
                        raise MCPTransportError("MCP connection changed during discovery")
                    self._tools = copy.deepcopy(tools)
                return copy.deepcopy(self._tools)

    async def request(self, label: str, send) -> Any:
        """Run one request on the live connection; `send(session)` performs it.

        A request that exceeds `request_timeout` fails alone. A transport failure
        invalidates the connection it was sent on. Protocol errors are raised as such.
        """
        await self.connect()
        dispatch = (self._attempt, self.session, self._task)
        deadline = asyncio.timeout(self.request_timeout)
        try:
            async with deadline:
                return await send(dispatch[1])
        except Exception as exc:
            if isinstance(exc, TimeoutError) and deadline.expired():
                # Only this request was too slow: other calls on the connection go on.
                raise MCPTimeoutError(
                    f"MCP {label} did not answer within {self.request_timeout:g}s; "
                    "it may still be running or have completed",
                    dispatched=True,
                ) from None
            error = classify_error(exc)
            if isinstance(error, MCPTransportError) and all(
                old is current
                for old, current in zip(dispatch, (self._attempt, self.session, self._task))
            ):
                self.session = None
                self.state = ConnectionState.FAILED
                self._error = error
                if self._task is not None:
                    self._task.cancel()
            if error is exc:
                raise
            raise error from exc

    async def call_tool(self, name: str, arguments: dict) -> Any:
        """Call once; protocol/transport exceptions stay distinct from tool failures."""
        t0, attempt = time.monotonic(), self._attempt
        sink = _progress.current()  # The SDK reports from its own task; capture the caller's.
        extra = {}
        if sink is not None:

            async def forward(done: float, total: Optional[float] = None, message: Optional[str] = None):
                sink.update(done / total if total else None, message)

            extra["progress_callback"] = forward
        result = await self.request(
            f"tool {name!r}", lambda session: session.call_tool(name, arguments=arguments, **extra)
        )
        _bus.emit(
            {
                "type": "mcp.tool",
                "server": self.server.name,
                "attempt_id": id(self._attempt or attempt),
                "name": name,
                "args": arguments,
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
        )
        return result

    async def list_resources(self) -> list:
        return await self.request("resource listing", lambda s: list_all(s, "list_resources", "resources"))

    async def read_resource(self, uri: str) -> dict:
        return json_value(await self.request(f"resource {uri!r}", lambda s: s.read_resource(uri)))

    async def list_prompts(self) -> list:
        return await self.request("prompt listing", lambda s: list_all(s, "list_prompts", "prompts"))

    async def get_prompt(self, name: str, arguments: dict | None = None) -> dict:
        send = lambda s: s.get_prompt(name, arguments=arguments or {})  # noqa: E731
        return json_value(await self.request(f"prompt {name!r}", send))

    async def close(self) -> None:
        self._tools = None
        await super().close()
