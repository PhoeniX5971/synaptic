"""Stdio MCP server for hub recovery tests, steered by flag files in a state directory.

Usage: hub_server.py <state-dir>. Each start appends its pid to `starts`. With a
`crash` file present it exits at once; with an `extra` file it offers `extra`
instead of `legacy`, simulating a server that restarted with a different tool list.
"""

import asyncio
import os
import sys
from pathlib import Path

try:
    from mcp.server.fastmcp import Context, FastMCP
except ImportError:  # MCP SDK 2 renamed it
    from mcp.server.mcpserver import Context, MCPServer as FastMCP

state = Path(sys.argv[1])
with (state / "starts").open("a") as log:
    log.write(f"{os.getpid()}\n")
if (state / "crash").exists():
    sys.exit(3)

server = FastMCP("hub-fixture")


@server.tool()
async def echo(text: str) -> str:
    return text


@server.tool()
async def nap(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "woke"


@server.tool()
async def pid() -> int:
    return os.getpid()


@server.tool()
async def count(steps: int, ctx: Context) -> str:
    for step in range(1, steps + 1):
        await ctx.report_progress(step, steps, f"step {step}")
    return "counted"


@server.tool()
async def die() -> str:
    os._exit(1)


@server.resource("fixture://greeting")
def greeting() -> str:
    return "hello from a resource"


@server.prompt()
def review(topic: str) -> str:
    return f"Review {topic} carefully."


if (state / "extra").exists():

    @server.tool()
    async def extra() -> str:
        return "extra"

else:

    @server.tool()
    async def legacy() -> str:
        return "legacy"


server.run("stdio")
