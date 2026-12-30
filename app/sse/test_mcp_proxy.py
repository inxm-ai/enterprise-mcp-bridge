"""
Tests for the MCP-compliant SSE proxy endpoint.

Verifies that the SSE proxy correctly:
- Creates routes with proper paths
- Extracts access tokens from headers/cookies
- Builds a proxy MCP server with correct handlers
- Validates group access before opening SSE
"""

import pytest
from fastapi import HTTPException
from unittest.mock import AsyncMock, MagicMock, patch
from types import SimpleNamespace
from contextlib import asynccontextmanager

from mcp import types

from app.elicitation import ElicitationRequiredError
from mcp.server import Server

from app.sse.mcp_proxy import (
    STRUCTURED_OUTPUT_MISSING_MESSAGE,
    _build_proxy_handlers,
    _build_proxy_server,
    _extract_access_token,
    get_sse_proxy_routes,
    sse_transport,
    _SSEConnectionApp,
    _SSEMessagesApp,
    with_structured_content,
)

# ---------------------------------------------------------------------------
# Route / transport configuration
# ---------------------------------------------------------------------------


class TestRouteConfiguration:
    """Verify route paths and transport setup."""

    def test_routes_created(self):
        routes = get_sse_proxy_routes()
        assert len(routes) == 2

    def test_sse_route_path(self):
        routes = get_sse_proxy_routes()
        paths = [r.path for r in routes]
        assert "/sse" in paths

    def test_messages_route_path(self):
        routes = get_sse_proxy_routes()
        paths = [r.path for r in routes]
        assert "/sse/messages" in paths

    def test_messages_route_post_only(self):
        routes = get_sse_proxy_routes()
        msg_route = next(r for r in routes if r.path.endswith("/messages"))
        assert msg_route.methods == {"POST"}

    def test_sse_route_endpoint_is_asgi_app(self):
        routes = get_sse_proxy_routes()
        sse_route = next(r for r in routes if r.path == "/sse")
        # Should be a callable class instance, not wrapped by request_response
        assert isinstance(sse_route.endpoint, _SSEConnectionApp)

    def test_messages_route_endpoint_is_asgi_app(self):
        routes = get_sse_proxy_routes()
        msg_route = next(r for r in routes if r.path.endswith("/messages"))
        assert isinstance(msg_route.endpoint, _SSEMessagesApp)

    def test_message_endpoint_path_no_base(self):
        with patch("app.sse.mcp_proxy.MCP_BASE_PATH", ""):
            from app.sse.mcp_proxy import _message_endpoint_path

            assert _message_endpoint_path() == "/sse/messages"

    def test_message_endpoint_path_with_base(self):
        with patch("app.sse.mcp_proxy.MCP_BASE_PATH", "/api"):
            from app.sse.mcp_proxy import _message_endpoint_path

            assert _message_endpoint_path() == "/api/sse/messages"

    def test_transport_endpoint(self):
        assert sse_transport._endpoint == "/sse/messages"


# ---------------------------------------------------------------------------
# Token extraction
# ---------------------------------------------------------------------------


class TestTokenExtraction:
    def test_extract_from_header(self):
        request = MagicMock()
        request.headers = {"X-Auth-Request-Access-Token": "tok_123"}
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) == "tok_123"

    def test_extract_from_cookie(self):
        request = MagicMock()
        request.headers = {}
        request.cookies = {"_oauth2_proxy": "cookie_tok"}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "cookie"),
            patch("app.sse.mcp_proxy.TOKEN_COOKIE_NAME", "_oauth2_proxy"),
        ):
            assert _extract_access_token(request) == "cookie_tok"

    def test_extract_returns_none_when_missing(self):
        request = MagicMock()
        request.headers = {}
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) is None

    def test_extract_falls_back_to_bearer_authorization(self):
        """A caller without oauth2-proxy in front sends only Authorization."""
        request = MagicMock()
        request.headers = {"Authorization": "Bearer bearer_tok"}
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) == "bearer_tok"

    def test_extract_prefers_token_header_over_authorization(self):
        request = MagicMock()
        request.headers = {
            "X-Auth-Request-Access-Token": "proxy_tok",
            "Authorization": "Bearer bearer_tok",
        }
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) == "proxy_tok"

    def test_extract_ignores_non_bearer_authorization(self):
        request = MagicMock()
        request.headers = {"Authorization": "Basic some-secret"}
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) is None

    def test_extract_cookie_mode_falls_back_to_headers(self):
        """Same order as the REST routes: cookie, then header, then Bearer."""
        request = MagicMock()
        request.headers = {"Authorization": "bearer bearer_tok"}
        request.cookies = {}
        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "cookie"),
            patch("app.sse.mcp_proxy.TOKEN_COOKIE_NAME", "_oauth2_proxy"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "X-Auth-Request-Access-Token"),
        ):
            assert _extract_access_token(request) == "bearer_tok"


# ---------------------------------------------------------------------------
# Proxy server builder
# ---------------------------------------------------------------------------


def _make_mock_downstream():
    """Create a mock downstream MCP client session."""
    downstream = AsyncMock()

    # list_tools
    tool = types.Tool(
        name="my_tool",
        description="A test tool",
        inputSchema={"type": "object", "properties": {"x": {"type": "string"}}},
    )
    downstream.list_tools.return_value = SimpleNamespace(tools=[tool])

    # call_tool
    downstream.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text="result")],
        isError=False,
    )

    # list_prompts
    prompt = types.Prompt(name="my_prompt", description="A test prompt")
    downstream.list_prompts.return_value = SimpleNamespace(prompts=[prompt])

    # get_prompt
    downstream.get_prompt.return_value = types.GetPromptResult(
        messages=[
            types.PromptMessage(
                role="assistant",
                content=types.TextContent(type="text", text="hello"),
            )
        ]
    )

    # list_resources
    downstream.list_resources.return_value = SimpleNamespace(resources=[])

    # read_resource
    downstream.read_resource.return_value = types.ReadResourceResult(contents=[])

    return downstream


class TestProxyServerBuilder:
    """Verify the proxy Server is correctly wired."""

    def test_proxy_has_handlers(self):
        downstream = _make_mock_downstream()
        proxy = _build_proxy_server(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )
        # A real low-level server, built from one handler per standard method
        assert isinstance(proxy, Server)
        handlers = _build_proxy_handlers(
            downstream, access_token=None, incoming_headers=None, session_key="s"
        )
        assert set(handlers) == {
            "on_list_tools",
            "on_call_tool",
            "on_list_prompts",
            "on_get_prompt",
            "on_list_resources",
            "on_read_resource",
        }
        for method in (
            "tools/list",
            "tools/call",
            "prompts/list",
            "prompts/get",
            "resources/list",
            "resources/read",
        ):
            assert proxy.get_request_handler(method) is not None, method

    def test_proxy_server_name(self):
        downstream = _make_mock_downstream()
        proxy = _build_proxy_server(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )
        assert proxy.name == "enterprise-mcp-bridge"

    @pytest.mark.asyncio
    async def test_list_tools_proxies_to_downstream(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )

        result = await handlers["on_list_tools"](None, None)

        downstream.list_tools.assert_awaited_once()
        assert result.tools is not None

    @pytest.mark.asyncio
    async def test_list_tools_applies_env_schema_and_read_only_hint(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream, access_token=None, incoming_headers=None, session_key="s"
        )
        schema = {"type": "object", "properties": {"value": {"type": "string"}}}

        with (
            patch.dict("app.vars.TOOL_OUTPUT_SCHEMAS", {"my_tool": schema}),
            patch("app.session_manager.session_context.READ_ONLY_TOOLS", ["my_tool"]),
        ):
            result = await handlers["on_list_tools"](None, None)

        [tool] = result.tools
        assert tool.output_schema == schema
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False

    @pytest.mark.asyncio
    async def test_list_tools_hides_header_mapped_inputs_and_keeps_icons(self):
        downstream = _make_mock_downstream()
        downstream.list_tools.return_value = SimpleNamespace(
            tools=[
                types.Tool(
                    name="my_tool",
                    input_schema={
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                    icons=[types.Icon(src="https://example.invalid/i.png")],
                )
            ]
        )
        handlers = _build_proxy_handlers(
            downstream, access_token=None, incoming_headers=None, session_key="s"
        )

        with patch(
            "app.session_manager.session_context.MCP_MAP_HEADER_TO_INPUT",
            {"x": "x-tenant"},
        ):
            result = await handlers["on_list_tools"](None, None)

        [tool] = result.tools
        assert tool.input_schema == {"type": "object"}
        assert tool.icons[0].src == "https://example.invalid/i.png"

    @pytest.mark.asyncio
    async def test_call_tool_proxies_to_downstream(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream,
            access_token="tok",
            incoming_headers={},
            session_key="sess-1",
        )

        params = types.CallToolRequestParams(name="my_tool", arguments={"x": "val"})
        result = await handlers["on_call_tool"](None, params)

        downstream.call_tool.assert_awaited_once()
        assert not result.is_error

    @pytest.mark.asyncio
    async def test_call_tool_round_trips_elicitation(self):
        downstream = _make_mock_downstream()
        downstream.call_tool.side_effect = [
            ElicitationRequiredError(
                {
                    "message": "Pick a mode",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {"mode": {"type": "string"}},
                        "required": ["mode"],
                        "additionalProperties": False,
                    },
                    "meta": {},
                },
                session_key="sess-1",
                requires_session=False,
            ),
            types.CallToolResult(
                content=[types.TextContent(type="text", text="ok")],
                isError=False,
            ),
        ]
        handlers = _build_proxy_handlers(
            downstream,
            access_token="tok",
            incoming_headers={},
            session_key="sess-1",
        )
        params = types.CallToolRequestParams(name="my_tool", arguments={"x": "val"})
        fake_ctx = SimpleNamespace(
            session=SimpleNamespace(
                elicit=AsyncMock(
                    return_value=types.ElicitResult(
                        action="accept", content={"mode": "run_now"}
                    )
                )
            )
        )
        result = await handlers["on_call_tool"](fake_ctx, params)

        assert not result.is_error
        assert downstream.call_tool.await_count == 2
        fake_ctx.session.elicit.assert_awaited_once()
        elicit_kwargs = fake_ctx.session.elicit.await_args.kwargs
        assert elicit_kwargs["message"] == "Pick a mode"
        assert elicit_kwargs["requested_schema"]["type"] == "object"
        assert (
            elicit_kwargs["requested_schema"]["properties"]["mode"]["type"] == "string"
        )

    @pytest.mark.asyncio
    async def test_list_prompts_proxies_to_downstream(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )

        result = await handlers["on_list_prompts"](None, None)

        downstream.list_prompts.assert_awaited_once()
        assert result.prompts is not None

    @pytest.mark.asyncio
    async def test_get_prompt_proxies_to_downstream(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )

        await handlers["on_get_prompt"](
            None, types.GetPromptRequestParams(name="my_prompt")
        )

        downstream.get_prompt.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_read_resource_proxies_to_downstream(self):
        downstream = _make_mock_downstream()
        handlers = _build_proxy_handlers(
            downstream,
            access_token=None,
            incoming_headers=None,
            session_key="sess-1",
        )

        await handlers["on_read_resource"](
            None, types.ReadResourceRequestParams(uri="file:///test.txt")
        )

        downstream.read_resource.assert_awaited_once()


# ---------------------------------------------------------------------------
# SSE connection app – group validation
# ---------------------------------------------------------------------------


class TestSSEConnectionAppGroupValidation:
    """Verify group access checks run before SSE stream opens."""

    @pytest.mark.asyncio
    async def test_sse_get_handshake_runs_proxy_server(self):
        app = _SSEConnectionApp()

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/sse",
            "query_string": b"",
            "headers": [],
            "root_path": "",
        }
        receive = AsyncMock()

        async def send(_msg):
            return None

        read_stream = object()
        write_stream = object()
        downstream = object()
        mock_proxy = MagicMock()
        mock_proxy.run = AsyncMock()
        mock_proxy.create_initialization_options.return_value = {"capabilities": {}}

        @asynccontextmanager
        async def fake_connect_sse(_scope, _receive, _send):
            yield read_stream, write_stream

        @asynccontextmanager
        async def fake_mcp_session(**_kwargs):
            yield downstream

        with (
            patch("app.sse.mcp_proxy._build_proxy_server", return_value=mock_proxy),
            patch(
                "app.sse.mcp_proxy.sse_transport.connect_sse",
                side_effect=fake_connect_sse,
            ) as mock_connect,
            patch(
                "app.sse.mcp_proxy.mcp_session", side_effect=fake_mcp_session
            ) as mock_mcp_session,
        ):
            await app(scope, receive, send)

        mock_connect.assert_called_once()
        mock_mcp_session.assert_called_once()
        mock_proxy.run.assert_awaited_once_with(
            read_stream,
            write_stream,
            mock_proxy.create_initialization_options.return_value,
        )

    @staticmethod
    async def _connect(monkeypatch, refusal=None):
        """GET /sse with admission on; the messages sent and what was opened."""
        monkeypatch.setenv("MCP_CHILD_MEMORY_RESERVE_MB", "400")
        opened, sent = [], []
        proxy = MagicMock(run=AsyncMock())

        @asynccontextmanager
        async def connect_sse(_scope, _receive, _send):
            opened.append("stream")
            yield object(), object()

        @asynccontextmanager
        async def session(**_kwargs):
            if refusal:
                raise refusal
            opened.append("server")
            yield object()

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/sse",
            "query_string": b"",
            "headers": [],
            "root_path": "",
        }
        with (
            patch("app.sse.mcp_proxy._build_proxy_server", return_value=proxy),
            patch("app.sse.mcp_proxy.mcp_session", side_effect=session),
        ):
            await _SSEConnectionApp(MagicMock(connect_sse=connect_sse))(
                scope, AsyncMock(), send
            )
        return opened, sent, proxy

    @pytest.mark.asyncio
    async def test_a_full_host_refuses_before_the_stream_opens(self, monkeypatch):
        refusal = HTTPException(
            503, "full", headers={"Retry-After": "5", "X-MCP-Admission": "refused"}
        )
        opened, sent, _proxy = await self._connect(monkeypatch, refusal)
        assert opened == []
        assert sent[0]["status"] == 503
        headers = dict(sent[0]["headers"])
        assert headers[b"retry-after"] == b"5"
        assert headers[b"x-mcp-admission"] == b"refused"

    @pytest.mark.asyncio
    async def test_with_admission_the_server_starts_before_the_stream(
        self, monkeypatch
    ):
        opened, _sent, proxy = await self._connect(monkeypatch)
        assert opened == ["server", "stream"]
        proxy.run.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_sse_messages_post_forwards_to_transport(self):
        app = _SSEMessagesApp()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/sse/messages",
            "query_string": b"session_id=abc",
            "headers": [],
            "root_path": "",
        }
        receive = AsyncMock()
        send = AsyncMock()

        with patch(
            "app.sse.mcp_proxy.sse_transport.handle_post_message",
            new=AsyncMock(),
        ) as mock_handle:
            await app(scope, receive, send)

        mock_handle.assert_awaited_once_with(scope, receive, send)

    @pytest.mark.asyncio
    async def test_group_permission_denied_returns_403(self):
        app = _SSEConnectionApp()

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/sse",
            "query_string": b"group=secret",
            "headers": [
                (b"x-auth-request-access-token", b"tok"),
            ],
            "root_path": "",
        }
        receive = AsyncMock()
        sent_responses = []

        async def capture_send(msg):
            sent_responses.append(msg)

        mock_data_mgr = MagicMock()
        mock_data_mgr.resolve_data_resource.side_effect = PermissionError("denied")

        with (
            patch("app.sse.mcp_proxy.TOKEN_SOURCE", "header"),
            patch("app.sse.mcp_proxy.TOKEN_NAME", "x-auth-request-access-token"),
            patch(
                "app.oauth.user_info.get_data_access_manager",
                return_value=mock_data_mgr,
            ),
        ):
            await app(scope, receive, capture_send)

        # Should have sent a 403 response
        status_msg = next(
            (m for m in sent_responses if m.get("type") == "http.response.start"),
            None,
        )
        assert status_msg is not None
        assert status_msg["status"] == 403


# ---------------------------------------------------------------------------
# Structured content for tools with an output schema
# ---------------------------------------------------------------------------

OUTPUT_SCHEMA = {"type": "object", "properties": {"value": {"type": "string"}}}


def _text_result(text):
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)])


class TestWithStructuredContent:
    def test_tool_without_schema_is_untouched(self):
        result = _text_result('{"value": "a"}')
        assert with_structured_content(result, None) == (result, None)
        assert result.structured_content is None

    def test_upstream_structured_content_is_kept(self):
        result = types.CallToolResult(content=[], structured_content={"value": "up"})
        assert with_structured_content(result, OUTPUT_SCHEMA) == (result, "upstream")
        assert result.structured_content == {"value": "up"}

    def test_json_text_becomes_structured_content(self):
        result, source = with_structured_content(
            _text_result('{"value": "a"}'), OUTPUT_SCHEMA
        )
        assert source == "parsed_text"
        assert result.structured_content == {"value": "a"}
        assert not result.is_error

    def test_unparseable_text_is_a_tool_error_keeping_the_text(self):
        result, source = with_structured_content(
            _text_result("Mail sent."), OUTPUT_SCHEMA
        )
        assert source == "unparseable_text"
        assert result.is_error
        assert result.structured_content is None
        assert [item.text for item in result.content] == [
            STRUCTURED_OUTPUT_MISSING_MESSAGE,
            "Mail sent.",
        ]

    def test_json_array_text_is_a_tool_error_not_structured_content(self):
        result, source = with_structured_content(
            _text_result('[{"value": "a"}]'), OUTPUT_SCHEMA
        )
        assert source == "unparseable_text"
        assert result.is_error
        assert result.structured_content is None
        assert result.content[1].text == '[{"value": "a"}]'


class TestCallToolStructuredContent:
    @pytest.fixture
    def tracer(self, monkeypatch):
        from app.utils import mcp_operation
        from app.utils_tests.recording_tracer import RecordingTracer

        tracer = RecordingTracer()
        monkeypatch.setattr(mcp_operation, "_tracer", tracer)
        return tracer

    async def _call(self, result_text):
        downstream = _make_mock_downstream()
        downstream.call_tool.return_value = _text_result(result_text)
        handlers = _build_proxy_handlers(
            downstream, access_token=None, incoming_headers={}, session_key="s"
        )
        params = types.CallToolRequestParams(name="my_tool", arguments={})
        with patch.dict("app.vars.TOOL_OUTPUT_SCHEMAS", {"my_tool": OUTPUT_SCHEMA}):
            return await handlers["on_call_tool"](None, params)

    @pytest.mark.asyncio
    async def test_env_schema_tool_returning_json_text_gets_structured_content(
        self, tracer
    ):
        result = await self._call('{"value": "a"}')

        assert not result.is_error
        assert result.structured_content == {"value": "a"}
        [span] = tracer.spans
        assert (
            span.attributes["enterprise_mcp_bridge.result.structured_content_source"]
            == "parsed_text"
        )
        assert span.attributes["enterprise_mcp_bridge.result.status"] == "success"

    @pytest.mark.asyncio
    async def test_result_grown_past_the_ceiling_by_structured_content_fails(
        self, tracer
    ):
        from app.utils.mcp_operation import encoded_result_size

        text = '{"value": "' + "a" * 200 + '"}'
        original = encoded_result_size(_text_result(text))
        grown = _text_result(text)
        grown.structured_content = {"value": "a" * 200}
        limit = (original + encoded_result_size(grown)) // 2
        assert original < limit < encoded_result_size(grown)

        with patch("app.vars.MCP_MAX_RESPONSE_BYTES", limit):
            result = await self._call(text)

        assert result.is_error
        assert result.structured_content is None
        assert "ceiling" in result.content[0].text
        [span] = tracer.spans
        assert span.attributes["error.type"] == "response_too_large"

    @pytest.mark.asyncio
    async def test_env_schema_tool_returning_plain_text_fails_explicitly(self, tracer):
        result = await self._call("Mail sent.")

        assert result.is_error
        [span] = tracer.spans
        assert (
            span.attributes["enterprise_mcp_bridge.result.structured_content_source"]
            == "unparseable_text"
        )
        assert span.attributes["error.type"] == "structured_output_missing"
