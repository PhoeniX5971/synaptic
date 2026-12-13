"""Bridge the MCP SDK 1 and SDK 2 APIs that the tests and fixtures touch."""

import mcp.shared.exceptions as _exceptions

SDK2 = not hasattr(_exceptions, "McpError")

if SDK2:
    from mcp.server.mcpserver import MCPServer as FastServer
    from mcp_types import ErrorData
else:
    from mcp.server.fastmcp import FastMCP as FastServer
    from mcp.types import ErrorData


def sdk_error(code: int, message: str, data=None):
    """The SDK's JSON-RPC error exception, however this SDK version constructs it."""
    if SDK2:
        return _exceptions.MCPError(code, message, data)
    return _exceptions.McpError(ErrorData(code=code, message=message, data=data))


def http_app(name: str, register):
    """A stateless JSON streamable-HTTP app; `register(server)` adds its tools."""
    if SDK2:
        server = FastServer(name)
        register(server)
        return server.streamable_http_app(stateless_http=True, json_response=True)
    server = FastServer(name, stateless_http=True, json_response=True)
    register(server)
    return server.streamable_http_app()
