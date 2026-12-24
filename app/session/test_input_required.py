"""Tool calls on a stateless server that asks for approval with ``input_required``.

The fake behaves like Google's hosted Workspace MCP servers: it answers the
handshake, but refuses a write whose ``tools/call`` does not carry the client's
capabilities; ``server/discover`` offers 2026-07-28, where a write returns the
approval form instead of calling the client back.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp.shared.exceptions import MCPError

import app.vars as bridge_vars
from app.elicitation import ElicitationRequiredError, get_elicitation_coordinator
from app.session import client_strategy

CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
APPROVAL_SCHEMA = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {
        "approval_choice": {
            "type": "string",
            "title": "Allow the agent to use create_event?",
            "enum": ["ALLOW_ONCE", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"],
            "enumNames": ["Allow once", "Always allow this tool", "Don't allow"],
        }
    },
}


class _FakeServer:
    def __init__(self, *, discover=True, refuses=True):
        self.discover = discover
        self.refuses = refuses
        self.methods: list[str] = []
        self.calls: list[dict] = []

    def answer(self, method, params):
        if method == "initialize":
            return {
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "StatelessServer", "version": "1"},
            }
        if method == "server/discover" and self.discover:
            return {
                "resultType": "complete",
                "supportedVersions": ["2025-11-25", "2026-07-28"],
                "capabilities": {"tools": {}},
                "ttlMs": 0,
                "cacheScope": "public",
            }
        if method == "tools/list":
            return {
                "resultType": "complete",
                "tools": [{"name": "create_event", "inputSchema": {"type": "object"}}],
                "ttlMs": 0,
                "cacheScope": "public",
            }
        if method == "tools/call":
            return self._call(params)
        raise LookupError(method)

    def _call(self, params):
        self.calls.append(params)
        if not self.refuses:
            return {"content": [{"type": "text", "text": "created"}]}
        capabilities = (params.get("_meta") or {}).get(CAPABILITIES_KEY) or {}
        if "elicitation" not in capabilities:
            raise PermissionError("elicitation")
        responses = params.get("inputResponses")
        if not responses:
            return {
                "resultType": "input_required",
                "inputRequests": {
                    "approval_choice": {
                        "method": "elicitation/create",
                        "params": {
                            "mode": "form",
                            "message": "Create the event?",
                            "requestedSchema": APPROVAL_SCHEMA,
                        },
                    }
                },
                "requestState": "state-1",
            }
        return {
            "resultType": "complete",
            "content": [{"type": "text", "text": "created"}],
        }


@pytest.fixture
def upstream():
    servers = []

    def start(**options):
        fake = _FakeServer(**options)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body=None):
                data = json.dumps(body).encode() if body else b""
                self.send_response(status)
                if body:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(405)

            def do_DELETE(self):
                self._send(200)

            def do_POST(self):
                message = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                fake.methods.append(message["method"])
                if "id" not in message:
                    return self._send(202)
                reply = {"jsonrpc": "2.0", "id": message["id"]}
                try:
                    reply["result"] = fake.answer(
                        message["method"], message.get("params") or {}
                    )
                except LookupError:
                    reply["error"] = {"code": -32601, "message": "Method not found"}
                except PermissionError:
                    reply["error"] = {
                        "code": -32021,
                        "message": "private upstream text",
                        "data": {"requiredCapabilities": {"elicitation": {"form": {}}}},
                    }
                self._send(200, reply)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        fake.url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
        return fake

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def _default_negotiation(monkeypatch):
    monkeypatch.setattr(client_strategy, "MCP_PROTOCOL_NEGOTIATION", "legacy")
    monkeypatch.setattr(bridge_vars, "MCP_ELICITATION_AUTO_ACCEPT", True)


def _strategy(url, session_key=None):
    return client_strategy.RemoteMCPClientStrategy(
        url,
        access_token=None,
        requested_group=None,
        anon=True,
        session_key=session_key,
    )


@pytest.mark.asyncio
async def test_a_refused_sessionless_write_is_approved_once_and_sent_again(
    upstream,
):
    fake = upstream()

    async with _strategy(fake.url).session() as session:
        assert session.protocol_version == "2025-11-25"
        assert "server/discover" not in fake.methods
        result = await session.call_tool("create_event", {"summary": "standup"})
        assert session.protocol_version == "2026-07-28"

    assert result.content[0].text == "created"
    assert [m for m in fake.methods if m != "tools/list"] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "server/discover",
        "tools/call",
        "tools/call",
    ]
    refused, first, second = fake.calls
    assert refused["arguments"] == first["arguments"]
    assert "inputResponses" not in first and "requestState" not in first
    assert second["arguments"] == first["arguments"] == {"summary": "standup"}
    assert second["requestState"] == "state-1"
    assert second["inputResponses"]["approval_choice"] == {
        "action": "accept",
        "content": {"approval_choice": "ALLOW_ONCE"},
    }


@pytest.mark.asyncio
async def test_a_call_with_a_session_asks_the_person_then_resumes(upstream):
    fake = upstream()
    key = "sess-input-required"

    async with _strategy(fake.url, session_key=key).session() as session:
        with pytest.raises(ElicitationRequiredError) as asked:
            await session.call_tool("create_event", {})
        assert asked.value.payload["requestedSchema"] == APPROVAL_SCHEMA
        assert len(fake.calls) == 2

        get_elicitation_coordinator().submit_response(
            key, {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}}
        )
        result = await session.call_tool("create_event", {})

    assert result.content[0].text == "created"
    assert fake.calls[-1]["requestState"] == "state-1"


@pytest.mark.asyncio
async def test_without_auto_accept_the_question_reaches_the_caller(
    upstream, monkeypatch
):
    monkeypatch.setattr(bridge_vars, "MCP_ELICITATION_AUTO_ACCEPT", False)
    fake = upstream()

    with pytest.raises(ElicitationRequiredError):
        async with _strategy(fake.url).session() as session:
            await session.call_tool("create_event", {})

    assert len(fake.calls) == 2


@pytest.mark.asyncio
async def test_a_server_that_never_refuses_is_left_on_the_handshake(upstream):
    fake = upstream(refuses=False)

    async with _strategy(fake.url).session() as session:
        await session.call_tool("create_event", {})
        assert session.protocol_version == "2025-11-25"

    assert "server/discover" not in fake.methods
    assert fake.methods.count("tools/call") == 1


@pytest.mark.asyncio
async def test_without_a_modern_revision_the_refusal_stands(upstream, caplog):
    fake = upstream(discover=False)

    with pytest.raises(MCPError) as refused:
        async with _strategy(fake.url).session() as session:
            try:
                await session.call_tool("create_event", {})
            except MCPError:
                # The session is still usable after the unanswered probe.
                await session.list_tools()
                raise

    assert "tools/list" in fake.methods[fake.methods.index("server/discover") :]
    assert refused.value.code == -32021
    assert refused.value.error.message == "private upstream text"
    assert fake.methods.count("server/discover") == 1
    assert fake.methods.count("tools/call") == 1
    assert (
        "Upstream requires client capabilities: {'elicitation': {'form': {}}}"
        in caplog.text
    )
    assert "private upstream text" not in caplog.text
