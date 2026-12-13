"""Public error categories at MCP protocol and transport boundaries."""

from typing import Any


class MCPTransportError(ConnectionError):
    """The connection failed; a dispatched tool may already have had effects."""


class MCPConnectTimeout(MCPTransportError, TimeoutError):
    """A server did not become ready in time: a transport failure and a timeout."""


class MCPTimeoutError(TimeoutError):
    """A deadline passed. `dispatched` says whether the request had been sent.

    When dispatched, the tool may still be running or may have completed; the
    connection itself is not treated as failed.
    """

    def __init__(self, message: str, dispatched: bool) -> None:
        super().__init__(message)
        self.dispatched = dispatched


class MCPProtocolError(RuntimeError):
    """A JSON-RPC error, distinct from a tool's isError result."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class MCPDiscoveryError(ValueError):
    """A discovery refresh was rejected; no partial catalog was published."""


def classify_error(error: Exception) -> Exception:
    import importlib

    # MCP SDK 2 renamed the error class (McpError -> MCPError) and moved the constants.
    sdk = importlib.import_module("mcp.shared.exceptions")
    McpError: Any = getattr(sdk, "MCPError", None) or getattr(sdk, "McpError")
    try:
        constants: Any = importlib.import_module("mcp_types")
    except ImportError:
        constants = importlib.import_module("mcp.types")
    CONNECTION_CLOSED = constants.CONNECTION_CLOSED
    import anyio
    import httpx
    from .results import json_value

    transport_errors: tuple = (httpx.TransportError,)
    try:  # MCP SDK 2 speaks HTTP through httpx2.
        transport_errors += (importlib.import_module("httpx2").TransportError,)
    except ImportError:
        pass

    if isinstance(error, McpError):
        if error.error.code in (CONNECTION_CLOSED, 408):
            return MCPTransportError("MCP connection closed or timed out")
        return MCPProtocolError(error.error.code, error.error.message, json_value(error.error.data))
    if isinstance(
        error,
        (
            OSError,
            TimeoutError,
            *transport_errors,
            anyio.BrokenResourceError,
            anyio.ClosedResourceError,
        ),
    ):
        return MCPTransportError("MCP transport failed; tool completion may be unknown")
    return error


def startup_error(server_name: str, error: BaseException) -> MCPTransportError:
    """One clear, secret-free transport error for a server that failed to start.

    SDK startup failures arrive as exception groups around unrelated types; the
    innermost cause is named. URLs lose their query string and credentials, and the
    original exception is not chained, so a credential in a URL cannot reach a traceback.
    """
    from ..logging._privacy import sanitize

    leaf = error
    while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
        leaf = leaf.exceptions[0]
    detail = sanitize(f"{type(leaf).__name__}: {leaf}")
    wrapped = MCPTransportError(f"MCP server {server_name!r} failed to start: {detail}")
    wrapped.__suppress_context__ = True
    return wrapped
