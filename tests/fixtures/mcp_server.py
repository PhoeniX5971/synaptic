"""Credential-free real MCP server used only by local transport tests.

Two pages of tools (`mixed`, then `fail`), a mixed-content result with metadata, a
JSON-RPC protocol error for the tool `protocol`, and `die` to end the process. The
MCP SDK changed its low-level server API between major versions 1 and 2, so the same
behaviour is wired up twice.
"""

import asyncio
import os
import sys

import mcp.shared.exceptions as sdk_exceptions
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

SDK2 = not hasattr(sdk_exceptions, "McpError")
if SDK2:
    import mcp_types as types
else:
    from mcp import types


def tools_page(cursor):
    name = "mixed" if cursor is None else "fail"
    page = {"tools": [{"name": name, "inputSchema": {"type": "object", "properties": {}}}]}
    if cursor is None:
        page["nextCursor"] = "second"
    return types.ListToolsResult.model_validate(page)


def tool_result(name):
    if name == "die":
        asyncio.get_running_loop().call_later(0.05, os._exit, 0)
    return types.CallToolResult.model_validate(
        {
            "content": [
                {"type": "text", "text": "caption"},
                {"type": "image", "data": "AA==", "mimeType": "image/png"},
            ],
            "structuredContent": {"pid": os.getpid()},
            "isError": name == "fail",
            "_meta": {"fixture": True},
        }
    )


def protocol_error():
    if SDK2:
        return sdk_exceptions.MCPError(-32602, "fixture protocol error", {"field": "x"})
    data = types.ErrorData(code=-32602, message="fixture protocol error", data={"field": "x"})
    return sdk_exceptions.McpError(data)


def build_v2():
    async def on_list_tools(context, params):
        return tools_page(params.cursor if params else None)

    async def on_call_tool(context, params):
        if params.name == "protocol":
            raise protocol_error()
        return tool_result(params.name)

    return Server("synaptic-fixture", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def build_v1():
    server = Server("synaptic-fixture")

    @server.list_tools()
    async def list_tools(request: types.ListToolsRequest) -> types.ListToolsResult:
        return tools_page(request.params.cursor if request and request.params else None)

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        return tool_result(name)

    original = server.request_handlers[types.CallToolRequest]

    async def with_protocol_error(request):
        if request.params.name == "protocol":
            raise protocol_error()
        return await original(request)

    server.request_handlers[types.CallToolRequest] = with_protocol_error
    return server


async def main():
    if len(sys.argv) > 1 and sys.argv[1] == "hang":
        await asyncio.Future()
    server = build_v2() if SDK2 else build_v1()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
