# Core: MCP

`MCPHub` connects Model Context Protocol servers and exposes what they offer.

```python
from synaptic import Agent, MCPHub, StdioMCPServer, HttpMCPServer

hub = MCPHub([
    StdioMCPServer("files", "python", ["files_server.py"]),
    HttpMCPServer("search", "https://example.test/mcp", headers={"Authorization": "Bearer ..."}),
])
await hub.load_all()                                   # discover and register every server's tools
agent = Agent(model, tool_registry=hub.registry)
...
await hub.close()
```

## Tools

`load_server(name)` / `load_all()` publish a server's tools into `hub.registry` as
`<server>__<tool>`. `hub.enable_routing()` adds `mcp_list_servers`, `mcp_load_server`
and `mcp_unload_server`, so an agent can load servers on demand instead of having every
tool declared up front.

Progress notifications an MCP server sends during a tool call are delivered as
`tool_progress` events on the agent running the call (`fraction` is progress over total
when the server gives a total).

Servers can be added to and removed from a hub that is already in use:

```python
hub.add_server(StdioMCPServer("files", "files-mcp"))
await hub.load_server("files")      # connect and offer its tools
await hub.remove_server("files")    # disconnect and withdraw them
```

## Resources and prompts

```python
await hub.list_resources("files")                      # [{"uri", "name", ...}]
await hub.read_resource("files", "file:///notes.md")   # {"contents": [{"uri", "text" or "blob", ...}]}
await hub.list_prompts("files")                        # [{"name", "description", "arguments"}]
await hub.get_prompt("files", "review", {"topic": "the contract"})   # {"messages": [...]}
```

To let an agent browse them itself, add `hub.resource_tools()` to its tools: it gives
the model `mcp_list_resources`, `mcp_read_resource`, `mcp_list_prompts` and
`mcp_get_prompt`. Errors from those tools are returned to the model.

## Limits and recovery

- `timeout` bounds a whole hub operation, `request_timeout` one request (default 30s) and
  `connect_timeout` one server start (default 10s). A slow request fails alone with
  `MCPTimeoutError`; the connection and other requests are unaffected.
- A server that dies is reconnected on the next use, after `reconnect_backoff`; its tool
  list is re-read afterwards. Resources and prompts recover the same way.
- `concurrency` (default 4) is shared across all servers.

Exact behaviour is in [runtime contracts](../contracts.md); limits in
[support](../support.md).
