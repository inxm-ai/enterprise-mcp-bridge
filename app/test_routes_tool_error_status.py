import json
import pytest
from unittest.mock import patch, AsyncMock
from fastapi.testclient import TestClient
from mcp import types
from app.server import app as fastapi_app
from app.routes import (
    HTTP_STATUS_TOOL_EXECUTION_ERROR,
    HTTP_STATUS_TOOL_RETRYABLE_ERROR,
    HTTP_STATUS_TOOL_UPSTREAM_TIMEOUT,
)
from pydantic import BaseModel


class MockContent(BaseModel):
    text: str
    type: str = "text"
    structuredContent: dict | None = None


class MockResult(BaseModel):
    content: list[MockContent]
    isError: bool = False
    structuredContent: dict | None = None


@pytest.fixture
def client():
    return TestClient(fastapi_app)


@pytest.fixture
def mock_session_context():
    with patch("app.routes.mcp_session_context") as mock_ctx:
        mock_session = AsyncMock()
        mock_ctx.return_value.__aenter__.return_value = mock_session
        yield mock_session


def _call_failing_tool(client, mock_session_context, text):
    mock_session_context.call_tool.return_value = MockResult(
        content=[MockContent(text=text)], isError=True
    )
    return client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )


def test_tool_execution_error_is_client_error_not_server_error(
    client, mock_session_context
):
    """A tool that ran and rejected the request must not look like a bridge fault.

    Callers key their retry decision off the status class, so a deterministic
    failure reported as 5xx gets retried until the budget is gone.
    """
    response = _call_failing_tool(
        client,
        mock_session_context,
        "Error executing tool search_social_media: Max 20 URLs are allowed.",
    )

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR
    assert 400 <= response.status_code < 500
    assert "Max 20 URLs are allowed." in json.dumps(response.json()["detail"])


def test_upstream_timeout_stays_retryable(client, mock_session_context):
    """A timeout is transient — the same call may succeed on retry.

    It must map to 5xx (504), never the terminal 4xx bucket: callers route
    4xx to a no-retry failure, which would kill the task over a blip.
    """
    response = _call_failing_tool(
        client,
        mock_session_context,
        # tavily-python's TimeoutError text, as flattened by FastMCP.
        "Error executing tool crawl: Request timed out after 60 seconds.",
    )

    assert response.status_code == HTTP_STATUS_TOOL_UPSTREAM_TIMEOUT
    assert response.status_code >= 500
    assert "timed out" in json.dumps(response.json()["detail"])


def test_timeout_detection_is_case_insensitive(client, mock_session_context):
    response = _call_failing_tool(
        client,
        mock_session_context,
        "Error executing tool fetch: Timed Out waiting for upstream.",
    )

    assert response.status_code == HTTP_STATUS_TOOL_UPSTREAM_TIMEOUT


def test_discovery_timeout_is_a_retryable_http_504_without_executing_a_tool(
    client, mock_session_context, monkeypatch
):
    """A stalled vendor tools/list must not become a generic 500 or 401."""
    import asyncio
    from types import SimpleNamespace
    from app.session_manager import session_context as sc

    async def listing():
        await asyncio.Event().wait()

    downstream = SimpleNamespace(list_tools=listing, call_tool=AsyncMock())

    async def prepare_then_call(*args):
        await sc.resilient_list_tools(downstream)
        return await downstream.call_tool(*args)

    monkeypatch.setattr(sc.app_vars, "MCP_DISCOVERY_TIMEOUT_SECONDS", 0.02)
    mock_session_context.call_tool.side_effect = prepare_then_call
    response = client.post("/tools/browse", json={})
    assert response.status_code == 504
    assert response.json()["detail"]["error"] == "upstream_discovery_timeout"
    assert response.json()["detail"]["retryable"] is True
    downstream.call_tool.assert_not_awaited()


def test_unknown_tool_still_maps_to_404(client, mock_session_context):
    response = _call_failing_tool(
        client, mock_session_context, "Unknown tool: nope_tool"
    )

    assert response.status_code == 404


def test_validation_error_still_maps_to_400(client, mock_session_context):
    response = _call_failing_tool(
        client, mock_session_context, "1 validation error for test_tool"
    )

    assert response.status_code == 400


def test_error_result_with_empty_content_does_not_crash(client, mock_session_context):
    """An isError result carrying no content used to raise IndexError, which the
    outer handler turned into a generic 500 that discarded the real error."""
    mock_session_context.call_tool.return_value = MockResult(content=[], isError=True)

    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR


def _typed_error(retryable: bool) -> dict:
    """The fleet's typed error result, as a tool returns it under structuredContent.result."""
    return {
        "result": {
            "status": "error",
            "contract_version": "1.0",
            "error": {
                "code": "busy",
                "message": "held elsewhere",
                "retryable": retryable,
            },
        }
    }


def test_retryable_typed_error_stays_retryable(client, mock_session_context):
    """A tool that says its failure is transient must not land in the terminal 4xx bucket."""
    mock_session_context.call_tool.return_value = MockResult(
        content=[MockContent(text="busy: held elsewhere (retryable)")],
        isError=True,
        structuredContent=_typed_error(retryable=True),
    )

    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == HTTP_STATUS_TOOL_RETRYABLE_ERROR
    assert response.status_code >= 500
    assert response.headers["Retry-After"]
    detail = response.json()["detail"]
    assert detail["isError"] is True
    assert detail["structuredContent"]["result"]["error"]["retryable"] is True


def test_typed_error_that_is_not_retryable_is_terminal(client, mock_session_context):
    mock_session_context.call_tool.return_value = MockResult(
        content=[MockContent(text="unknown_master: nope")],
        isError=True,
        structuredContent=_typed_error(retryable=False),
    )

    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR


def test_retryable_typed_error_wins_over_timeout_prose(client, mock_session_context):
    """The typed payload is the tool's own verdict; the text heuristics only cover tools without one."""
    mock_session_context.call_tool.return_value = MockResult(
        content=[MockContent(text="busy: lock timed out (retryable)")],
        isError=True,
        structuredContent=_typed_error(retryable=True),
    )

    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == HTTP_STATUS_TOOL_RETRYABLE_ERROR
    assert response.headers["Retry-After"]


def test_dict_shaped_error_result_keeps_its_envelope(client, mock_session_context):
    mock_session_context.call_tool.return_value = {
        "isError": True,
        "content": [{"type": "text", "text": "Unknown tool: nope_tool"}],
    }

    response = client.post(
        "/tools/nope_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == 404
    assert response.json()["detail"]["isError"] is True
    assert response.json()["detail"]["content"][0]["text"] == "Unknown tool: nope_tool"


def test_sdk_v2_error_detail_uses_the_wire_names(client, mock_session_context):
    mock_session_context.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text="busy")],
        isError=True,
        structuredContent=_typed_error(retryable=False),
    )

    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR
    detail = response.json()["detail"]
    assert detail["isError"] is True
    assert detail["structuredContent"]["result"]["error"]["code"] == "busy"
    assert "is_error" not in detail


def test_oversized_trace_pages_keep_their_typed_code_at_the_http_boundary(
    client, mock_session_context
):
    """CLI page reduction must distinguish a size ceiling from other tool failures."""
    from app.session_manager.trace_query_tools import RESPONSE_TOO_LARGE_CODE

    mock_session_context.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text="page exceeds response ceiling")],
        structured_content={
            "error": {"code": RESPONSE_TOO_LARGE_CODE, "retryable": False}
        },
        is_error=True,
    )
    response = client.post("/tools/get_trace_spans", json={"trace_id": "1" * 32})
    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR
    assert (
        response.json()["detail"]["structuredContent"]["error"]["code"]
        == RESPONSE_TOO_LARGE_CODE
    )
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize(
    "path,method,action",
    [("/tools", "get", "list_tools"), ("/tools/test_tool", "post", "call_tool")],
)
@pytest.mark.parametrize("failure", ["http", "protocol"])
def test_remote_discovery_and_tool_failures_keep_sanitized_diagnostics(
    client, mock_session_context, path, method, action, failure
):
    import httpx
    from mcp.shared.exceptions import MCPError

    request = httpx.Request(
        "GET", "https://user:canary-secret@remote.invalid/?token=canary-secret"
    )
    if failure == "http":
        error = httpx.HTTPStatusError(
            "canary-secret",
            request=request,
            response=httpx.Response(429, request=request, headers={"Retry-After": "9"}),
        )
    else:
        error = MCPError(-32603, "canary-secret 429", data={"token": "canary-secret"})
    getattr(mock_session_context, action).side_effect = ExceptionGroup(
        "canary-secret wrapper", [error]
    )
    response = getattr(client, method)(
        path,
        headers={"x-inxm-mcp-session": "test-session"},
        **({"json": {}} if method == "post" else {}),
    )
    assert response.status_code == (429 if failure == "http" else 502)
    assert "canary-secret" not in response.text
    if failure == "http":
        assert response.headers["Retry-After"] == "9"
    else:
        assert response.json()["detail"]["protocol_code"] == -32603
        assert "Retry-After" not in response.headers
    assert getattr(mock_session_context, action).await_count == 1


def test_tool_call_on_missing_resource_is_not_found(client, mock_session_context):
    from mcp.shared.exceptions import MCPError

    mock_session_context.call_tool.side_effect = ExceptionGroup(
        "wrapper", [MCPError(-32002, "canary-secret not found")]
    )
    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )
    assert response.status_code == 404
    assert response.json()["detail"]["protocol_code"] == -32002
    assert "canary-secret" not in response.text


SLACK_MISSING_SCOPE = (
    "Error executing tool reactions_add: "
    '{"ok": false, "error": "missing_scope", "needed": "reactions:write", '
    '"provided": "channels:read,chat:write"}'
)


@pytest.fixture
def personal_grant(monkeypatch):
    monkeypatch.setattr("app.vars.KEYCLOAK_PROVIDER_ALIAS", "slack")


def test_slack_missing_scope_is_typed_403(client, mock_session_context, personal_grant):
    response = _call_failing_tool(client, mock_session_context, SLACK_MISSING_SCOPE)

    assert response.status_code == 403
    assert response.headers["x-inxm-connection-code"] == "scope_missing"
    assert response.json() == {
        "detail": (
            "Slack needs more permissions for test_tool. Reconnect Slack to "
            "grant them. (upstream: missing_scope)"
        ),
        "code": "scope_missing",
        "provider": "slack",
        "tool": "test_tool",
        "missing_scopes": ["reactions:write"],
    }


def test_insufficient_scope_without_named_scopes(
    client, mock_session_context, personal_grant
):
    response = _call_failing_tool(
        client, mock_session_context, "Error: Insufficient_Scope for this request"
    )

    assert response.status_code == 403
    body = response.json()
    assert body["missing_scopes"] == []
    assert body["detail"].endswith("(upstream: Insufficient_Scope)")


def test_invalid_needed_scopes_are_dropped(
    client, mock_session_context, personal_grant
):
    response = _call_failing_tool(
        client,
        mock_session_context,
        'missing_scope {"needed": "a:b, <script>, ok.scope"}',
    )

    assert response.json()["missing_scopes"] == ["a:b", "ok.scope"]


def test_unmatched_error_stays_422(client, mock_session_context, personal_grant):
    response = _call_failing_tool(
        client, mock_session_context, "Error: channel_not_found"
    )

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR
    assert "x-inxm-connection-code" not in response.headers


def test_scope_error_on_non_oauth_credential_stays_422(
    client, mock_session_context, monkeypatch
):
    monkeypatch.setattr("app.vars.KEYCLOAK_PROVIDER_ALIAS", "")
    response = _call_failing_tool(client, mock_session_context, SLACK_MISSING_SCOPE)

    assert response.status_code == HTTP_STATUS_TOOL_EXECUTION_ERROR
    assert "x-inxm-connection-code" not in response.headers


def test_custom_scope_error_pattern(
    client, mock_session_context, personal_grant, monkeypatch
):
    monkeypatch.setenv("BRIDGE_SCOPE_ERROR_PATTERNS", "not_allowed_token_type, [bad")
    response = _call_failing_tool(
        client, mock_session_context, "Error: not_allowed_token_type"
    )

    assert response.status_code == 403
    assert response.json()["detail"].endswith("(upstream: not_allowed_token_type)")


def test_downstream_cannot_inject_connection_code(
    client, mock_session_context, personal_grant
):
    from fastapi import HTTPException

    mock_session_context.call_tool.side_effect = HTTPException(
        status_code=422,
        detail="nope",
        headers={"X-Inxm-Connection-Code": "scope_missing"},
    )
    response = client.post(
        "/tools/test_tool", headers={"x-inxm-mcp-session": "test-session"}, json={}
    )

    assert response.status_code == 422
    assert "x-inxm-connection-code" not in response.headers


@pytest.mark.asyncio
async def test_mcp_transport_prefixes_detail_and_keeps_is_error(monkeypatch):
    from types import SimpleNamespace

    from app.sse import mcp_proxy

    monkeypatch.setattr("app.vars.KEYCLOAK_PROVIDER_ALIAS", "slack")
    downstream = AsyncMock()
    downstream.list_tools.return_value = SimpleNamespace(
        tools=[
            types.Tool(
                name="reactions_add",
                description="d",
                inputSchema={"type": "object", "properties": {}},
            )
        ]
    )
    downstream.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text=SLACK_MISSING_SCOPE)],
        is_error=True,
    )
    handlers = mcp_proxy._build_proxy_handlers(downstream, None, {}, None)

    result = await handlers["on_call_tool"](
        None, types.CallToolRequestParams(name="reactions_add", arguments={})
    )

    assert result.is_error
    text = result.content[0].text
    assert text.startswith(
        "Slack needs more permissions for reactions_add. Reconnect Slack to "
        "grant them. (upstream: missing_scope) "
    )
    assert "reactions:write" in text
