"""A read-only tool's temporary error stays retryable; a write's never becomes so."""

import json
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from mcp import types

from app.routes import HTTP_STATUS_TOOL_EXECUTION_ERROR as TERMINAL
from app.routes import HTTP_STATUS_TOOL_RETRYABLE_ERROR as RETRYABLE
from app.server import app as fastapi_app
from app.session_manager import session_context

READ_ONLY = {"readOnlyHint": True}


def _busy(status=502):
    return json.dumps(
        {"error": "upstream_unavailable", "message": "Try again.", "status": status}
    )


@pytest.fixture
def call(monkeypatch):
    """Call `tool` through the bridge; the upstream lists `listed` and answers `text`."""

    def run(text, annotations=None, tool="thing", listed="thing"):
        class Upstream:
            async def list_tools(self):
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name=listed,
                            inputSchema={"type": "object"},
                            annotations=annotations,
                        )
                    ]
                )

            async def call_tool(self, name, args, **kwargs):
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=text)], isError=True
                )

        @asynccontextmanager
        async def fake_session(**kwargs):
            yield Upstream()

        monkeypatch.setattr(session_context, "mcp_session", fake_session)
        return TestClient(fastapi_app).post(f"/tools/{tool}", json={})

    return run


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_temporary_error_of_a_read_only_tool_is_retryable(call, status):
    response = call(_busy(status), READ_ONLY)

    assert response.status_code == RETRYABLE
    assert response.headers["Retry-After"]
    detail = response.json()["detail"]
    assert json.loads(detail["content"][0]["text"])["status"] == status
    assert "read_only" not in json.dumps(detail)


@pytest.mark.parametrize(
    "annotations", [None, {"readOnlyHint": False}, {"destructiveHint": True}]
)
def test_temporary_error_of_any_other_tool_is_terminal(call, annotations):
    """A write may have gone through before the error, so it must not run twice."""
    response = call(_busy(), annotations)

    assert response.status_code == TERMINAL
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize(
    "text",
    [
        _busy(400),
        _busy(500),
        _busy("502"),
        json.dumps({"error": "upstream_unavailable"}),
        json.dumps([502]),
        "502 Bad Gateway",
        "",
    ],
)
def test_other_errors_of_a_read_only_tool_are_terminal(call, text):
    assert call(text, READ_ONLY).status_code == TERMINAL


def test_a_read_looking_name_is_not_a_mark(call):
    response = call(_busy(), tool="get_thing", listed="GetThing", annotations=READ_ONLY)

    assert response.status_code == TERMINAL


def test_read_only_tools_marks_a_tool_the_server_does_not_list(call, monkeypatch):
    monkeypatch.setattr(session_context, "READ_ONLY_TOOLS", ["get_*"])

    response = call(_busy(), tool="get_thing", listed="GetThing")

    assert response.status_code == RETRYABLE


def test_effect_tools_wins_over_the_read_only_mark(call, monkeypatch):
    monkeypatch.setattr(session_context, "EFFECT_TOOLS", ["thing"])

    assert call(_busy(), READ_ONLY).status_code == TERMINAL


@pytest.mark.asyncio
async def test_persistent_sessions_carry_the_mark(monkeypatch):
    class Task:
        async def request(self, action):
            if action == "list_tools":
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name="read",
                            inputSchema={"type": "object"},
                            annotations=READ_ONLY,
                        ),
                        types.Tool(name="write", inputSchema={"type": "object"}),
                    ]
                )
            return {"content": [{"type": "text", "text": _busy()}], "isError": True}

    key = session_context.session_storage_key("s1")
    sessions = {key: Task()}

    async def keep(_):
        return None

    monkeypatch.setattr(session_context, "close_idle_sessions", keep)
    async with session_context.mcp_session_context(sessions, "s1", None, None) as s:
        assert (await s.call_tool("read", {}, None)).read_only is True
        assert (await s.call_tool("write", {}, None)).read_only is False
