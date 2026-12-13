"""MCP resources and prompts through the hub, with the same limits and recovery as tools."""

from typing import Any, List, Optional

from ..core.tool import Tool


class HubExtras:
    runtime: Any
    sessions: dict

    def _session(self, name: str) -> Any:
        raise NotImplementedError

    async def _ask(self, server: str, method: str, *arguments: Any) -> Any:
        self._session(server)
        async with self.runtime.operation(server):
            session = await self.runtime.revive(server)
            return await getattr(session, method)(*arguments)

    async def list_resources(self, server: str) -> list:
        """Resources a server offers: dicts with `uri`, `name` and optional description/type."""
        return await self._ask(server, "list_resources")

    async def read_resource(self, server: str, uri: str) -> dict:
        """A resource's contents: `{"contents": [{"uri", "mimeType", "text" or "blob"}]}`."""
        return await self._ask(server, "read_resource", uri)

    async def list_prompts(self, server: str) -> list:
        """Prompt templates a server offers: dicts with `name`, description and `arguments`."""
        return await self._ask(server, "list_prompts")

    async def get_prompt(self, server: str, name: str, arguments: Optional[dict] = None) -> dict:
        """A rendered prompt: `{"description", "messages": [{"role", "content"}]}`."""
        return await self._ask(server, "get_prompt", name, arguments)

    def resource_tools(self) -> List[Tool]:
        """Tools that let an agent browse resources and prompts itself; add them to an agent."""

        async def mcp_list_resources(server: str) -> dict:
            return {"server": server, "resources": await self.list_resources(server)}

        async def mcp_read_resource(server: str, uri: str) -> dict:
            return await self.read_resource(server, uri)

        async def mcp_list_prompts(server: str) -> dict:
            return {"server": server, "prompts": await self.list_prompts(server)}

        async def mcp_get_prompt(server: str, name: str, arguments: Optional[dict] = None) -> dict:
            return await self.get_prompt(server, name, arguments)

        def tool(function, description, **extra):
            properties = {"server": {"type": "string", "description": "MCP server name"}, **extra}
            required = [key for key in properties if key != "arguments"]
            parameters = {"type": "object", "properties": properties, "required": required}
            name = function.__name__
            declaration = {"name": name, "description": description, "parameters": parameters}
            return Tool(name, declaration, function, add_to_registry=False, metadata={"errors": "return"})

        text = {"type": "string"}
        return [
            tool(mcp_list_resources, "List the resources an MCP server offers."),
            tool(mcp_read_resource, "Read one MCP resource by its URI.", uri=text),
            tool(mcp_list_prompts, "List the prompt templates an MCP server offers."),
            tool(mcp_get_prompt, "Render an MCP prompt template.", name=text, arguments={"type": "object"}),
        ]
