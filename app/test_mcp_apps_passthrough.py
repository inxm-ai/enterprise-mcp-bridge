"""What an MCP Apps host needs from the REST routes, against a real server."""

import sys
import textwrap

import pytest
from fastapi.testclient import TestClient

SERVER = textwrap.dedent("""
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    import asyncio

    async def list_tools(ctx, params):
        extensions = ctx.session.client_params.capabilities.extensions or {}
        return types.ListToolsResult(tools=[types.Tool.model_validate({
            "name": "show_board", "inputSchema": {"type": "object"},
            "description": ",".join(extensions),
            "_meta": {"ui": {"resourceUri": "ui://board"}},
        })])

    async def call_tool(ctx, params):
        return types.CallToolResult.model_validate({
            "content": [{"type": "text", "text": "ok"}],
            "_meta": {"cursor": "for the page only"},
        })

    async def read_resource(ctx, params):
        return types.ReadResourceResult.model_validate({"contents": [{
            "uri": str(params.uri), "mimeType": "text/html;profile=mcp-app",
            "text": "<p>board</p>",
            "_meta": {"ui": {"csp": {"connectDomains": ["https://example.com"]}}},
        }]})

    async def main():
        server = Server("board", on_list_tools=list_tools, on_call_tool=call_tool,
                        on_read_resource=read_resource)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(main())
    """)


@pytest.fixture
def client(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    monkeypatch.setenv("MCP_SERVER_COMMAND", f"{sys.executable} {script}")
    monkeypatch.setattr(
        "app.session_manager.session_context.TOOLS_CACHE_FILE", tmp_path / "tools.json"
    )
    from app.server import app

    return TestClient(app)


def test_the_ui_extension_is_offered_and_the_tools_ui_listed(client):
    tool = client.get("/tools").json()[0]
    assert tool["meta"] == {"ui": {"resourceUri": "ui://board"}}
    assert tool["description"] == "io.modelcontextprotocol/ui"


def test_a_result_keeps_its_meta(client):
    result = client.post("/tools/show_board", json={}).json()
    assert result["_meta"] == {"cursor": "for the page only"}


def test_an_unlisted_resource_is_read_by_uri_with_its_csp(client):
    contents = client.post("/resources/read", json={"uri": "ui://board"}).json()[
        "contents"
    ]
    assert contents[0]["text"] == "<p>board</p>"
    assert contents[0]["_meta"]["ui"]["csp"]["connectDomains"] == [
        "https://example.com"
    ]
