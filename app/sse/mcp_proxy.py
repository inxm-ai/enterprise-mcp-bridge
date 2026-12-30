"""MCP-compliant SSE proxy endpoint.

Exposes the enterprise-mcp-bridge as a standard MCP SSE server.
Any MCP client can connect to ``GET /sse`` and communicate using the
standard MCP SSE transport protocol.  All requests are proxied to the
configured downstream MCP server with OAuth2 token exchange, tool
filtering, and header mapping applied.

Endpoints
---------
GET  {base}/sse              — Establish SSE connection
POST {base}/sse/messages     — JSON-RPC message channel
"""

import logging
import time
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from mcp import types
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.shared.exceptions import MCPError

from app import admission
from app.elicitation import ElicitationRequiredError, get_elicitation_coordinator
from app.multi_server import (
    configured_servers,
    is_multi_server_mode,
    session_storage_key,
)
from app.oauth.decorator import decorate_args_with_oauth_token
from app.oauth.user_info import (
    CallerNotAuthorizedError,
    ensure_caller_in_required_groups,
)
from app.oauth import scope_rejection
from app.oauth.connection_policy import enforce_connection_policy
from app.session import mcp_session
from app.session_manager.session_context import (
    ResponseTooLargeError,
    ToolPolicyDeniedError,
    enforce_response_ceiling,
    ensure_tool_allowed,
    inject_headers_into_args,
    list_resources as _list_resources_helper,
    listed_output_schema,
    map_mcp_tools,
)
from app.utils import mcp_fields
from app.utils.exception_logging import find_exception_in_exception_groups
from app.utils.structured_text_parser import structured_from_text_content
from app.utils.mcp_operation import (
    ERROR_TYPE_STRUCTURED_OUTPUT_MISSING,
    MCP_METHOD_PROMPTS_GET,
    MCP_METHOD_RESOURCES_READ,
    MCP_METHOD_TOOLS_CALL,
    STRUCTURED_CONTENT_SOURCE_ATTRIBUTE,
    STRUCTURED_CONTENT_SOURCE_TEXT,
    STRUCTURED_CONTENT_SOURCE_UNPARSEABLE,
    STRUCTURED_CONTENT_SOURCE_UPSTREAM,
    TRANSPORT_SSE,
    classify_error_result,
    downstream_call_kwargs,
    log_sanitized_exception,
    mcp_operation_span,
    safe_arg_keys,
)
from app.vars import (
    MCP_BASE_PATH,
    SERVICE_NAME,
    TOKEN_COOKIE_NAME,
    TOKEN_NAME,
    TOKEN_SOURCE,
)

logger = logging.getLogger("uvicorn.error")


# ---------------------------------------------------------------------------
# Legacy transport compatibility
# ---------------------------------------------------------------------------


def _message_endpoint_path() -> str:
    """Full relative path for the legacy single-server SSE messages endpoint."""
    base = (MCP_BASE_PATH or "").rstrip("/")
    return f"{base}/sse/messages"


# Keep these module-level symbols for existing callers/tests. Multi-server routes
# still create one dedicated transport per configured server.
sse_transport = SseServerTransport(_message_endpoint_path())


# ---------------------------------------------------------------------------
# Token / query helpers
# ---------------------------------------------------------------------------


BEARER_PREFIX = "bearer "


def _extract_access_token(request: Request) -> Optional[str]:
    """Extract the caller's access token, in the same order as the REST routes
    (app/oauth/token_dependency.get_access_token): the cookie when
    TOKEN_SOURCE=cookie, then the TOKEN_NAME header, then a standard
    ``Authorization: Bearer`` header. Clients without oauth2-proxy in front of
    the bridge (desktop clients, another bridge calling this one as a remote
    MCP server) send only the last.

    KEEP IN STEP with get_access_token: the two lookups are separate copies
    (that one is a FastAPI dependency, this one serves the raw ASGI SSE
    endpoint), and when the SSE copy lacked the Bearer fallback, Bearer-only
    callers were refused here while the REST routes accepted them. Change
    both together, or move both onto one shared helper."""
    if TOKEN_SOURCE == "cookie":
        cookie_value = request.cookies.get(TOKEN_COOKIE_NAME)
        if cookie_value:
            return cookie_value
    header_token = request.headers.get(TOKEN_NAME)
    if header_token:
        return header_token
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith(BEARER_PREFIX):
        return auth[len(BEARER_PREFIX) :]
    return None


# ---------------------------------------------------------------------------
# Proxy MCP Server builder
# ---------------------------------------------------------------------------


def _request_telemetry_context(ctx: Optional[ServerRequestContext]) -> dict:
    """Best-effort request/client identifiers from the low-level MCP context.

    Missing context is omitted, never fabricated; nothing here reads request
    arguments or results.
    """
    info: dict = {
        "request_id": None,
        "protocol_version": None,
        "client_name": None,
        "client_version": None,
    }
    if ctx is None:
        return info
    request_id = getattr(ctx, "request_id", None)
    if request_id is not None:
        info["request_id"] = str(request_id)
    protocol_version = getattr(ctx, "protocol_version", None)
    client_params = getattr(getattr(ctx, "session", None), "client_params", None)
    if client_params is not None:
        protocol_version = protocol_version or mcp_fields.read(
            client_params, "protocol_version", "protocolVersion"
        )
        client_info = mcp_fields.read(client_params, "client_info", "clientInfo")
        if client_info is not None:
            info["client_name"] = getattr(client_info, "name", None)
            info["client_version"] = getattr(client_info, "version", None)
    if protocol_version:
        info["protocol_version"] = str(protocol_version)
    return info


STRUCTURED_OUTPUT_MISSING_MESSAGE = (
    "The tool declares an output schema but returned neither structured "
    "content nor text that parses as a JSON object."
)


def with_structured_content(
    result: Any, output_schema: Optional[dict]
) -> tuple[Any, Optional[str]]:
    """The successful result with the structuredContent its output schema demands, and its source.

    MCP clients reject a schema tool's result without an object as
    structuredContent, so other text becomes an explicit tool error.
    """
    if output_schema is None:
        return result, None
    if mcp_fields.has_structured_content(result):
        return result, STRUCTURED_CONTENT_SOURCE_UPSTREAM
    parsed = structured_from_text_content(result)
    if not isinstance(parsed, dict):
        error = types.CallToolResult(
            content=[
                types.TextContent(type="text", text=STRUCTURED_OUTPUT_MISSING_MESSAGE),
                *mcp_fields.content(result),
            ],
            is_error=True,
        )
        return error, STRUCTURED_CONTENT_SOURCE_UNPARSEABLE
    mcp_fields.set_structured_content(result, parsed)
    return result, STRUCTURED_CONTENT_SOURCE_TEXT


def _build_proxy_handlers(
    downstream,
    access_token: Optional[str],
    incoming_headers: Optional[dict[str, str]],
    session_key: Optional[str],
    group: Optional[str] = None,
) -> dict[str, Callable[..., Awaitable[Any]]]:
    """The proxy's request handlers, keyed by the ``Server`` keyword each one wires into.

    Handlers take the low-level server's ``(ctx, params)``; ``_build_proxy_server``
    passes the dict straight to ``Server``. Kept apart so a test can call one.
    """
    coordinator = get_elicitation_coordinator()
    from app.app_facade.generated_app_tools import with_generated_ui_tools
    from app.session_manager.trace_query_tools import with_trace_query_tools

    downstream = with_generated_ui_tools(
        with_trace_query_tools(downstream), access_token, group, incoming_headers
    )

    async def still_allowed(listing: bool = False) -> None:
        # The SSE stream outlives the check made when it opened, and
        # ``POST /sse/messages`` carries no credential of its own: every
        # message re-checks the stream's caller, so token expiry and policy
        # changes apply within the authority's 30 s decision bound.
        await ensure_caller_in_required_groups(access_token)
        await enforce_connection_policy(access_token, listing=listing)

    async def list_tools(ctx, params) -> types.ListToolsResult:
        await still_allowed(listing=True)
        tools = await downstream.list_tools()
        return types.ListToolsResult(tools=map_mcp_tools(tools))

    async def call_tool(
        ctx, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        # The failures that mean "the tool ran, or was refused" leave as tool
        # errors, the same set the REST route maps to statuses. Anything else
        # is a bridge fault: it propagates, and the SDK answers with a generic
        # internal error rather than the exception's message.
        try:
            await still_allowed()
        except CallerNotAuthorizedError as exc:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=exc.detail)],
                is_error=True,
            )
        try:
            return await _call_tool(ctx, params)
        except (ToolPolicyDeniedError, ResponseTooLargeError, MCPError) as exc:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(exc))],
                is_error=True,
            )

    async def _call_tool(ctx, params: types.CallToolRequestParams):
        name = params.name
        arguments = params.arguments or {}
        with mcp_operation_span(
            method=MCP_METHOD_TOOLS_CALL,
            target=name,
            transport=TRANSPORT_SSE,
            session_value=session_key,
            access_token=access_token,
            arg_keys=safe_arg_keys(arguments),
            **_request_telemetry_context(ctx),
        ) as op:
            # Discovery filtering alone is bypassable by a direct call, so the
            # same policy check runs before any downstream contact.
            ensure_tool_allowed(name)
            tools = await downstream.list_tools()
            args = await decorate_args_with_oauth_token(
                tools, name, arguments, access_token
            )
            args = inject_headers_into_args(
                tools, name, args, incoming_headers, access_token
            )
            for _ in range(3):
                try:
                    result = await downstream.call_tool(
                        name,
                        args,
                        **downstream_call_kwargs(downstream.call_tool),
                    )
                    result = enforce_response_ceiling(result)
                    if mcp_fields.is_error(result):
                        result = scope_rejection.prefix_result(result, name)
                        op.record_error_result(classify_error_result(result), result)
                        return result
                    result, source = with_structured_content(
                        result, listed_output_schema(tools, name)
                    )
                    op.set_attribute(STRUCTURED_CONTENT_SOURCE_ATTRIBUTE, source)
                    if source in (
                        STRUCTURED_CONTENT_SOURCE_TEXT,
                        STRUCTURED_CONTENT_SOURCE_UNPARSEABLE,
                    ):
                        # The rewritten result is larger than the one measured above.
                        result = enforce_response_ceiling(result)
                    if source == STRUCTURED_CONTENT_SOURCE_UNPARSEABLE:
                        op.record_error_result(
                            ERROR_TYPE_STRUCTURED_OUTPUT_MISSING, result
                        )
                    else:
                        op.record_success(result)
                    return result
                except ElicitationRequiredError as exc:
                    if not session_key:
                        raise
                    session = getattr(ctx, "session", None)
                    if session is None:
                        raise
                    client_result = await session.elicit(
                        message=str(exc.payload.get("message") or ""),
                        requested_schema=exc.payload.get("requestedSchema") or {},
                    )
                    coordinator.submit_response(
                        session_key,
                        {
                            "action": client_result.action,
                            "content": client_result.content,
                        },
                    )
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text="Elicitation retry limit exceeded for proxied tool call",
                    )
                ],
                is_error=True,
            )

    async def list_prompts(ctx, params) -> types.ListPromptsResult:
        await still_allowed(listing=True)
        result = await downstream.list_prompts()
        prompts = list(result.prompts) if hasattr(result, "prompts") else list(result)
        return types.ListPromptsResult(prompts=prompts)

    async def get_prompt(
        ctx, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        await still_allowed()
        with mcp_operation_span(
            method=MCP_METHOD_PROMPTS_GET,
            target=params.name,
            transport=TRANSPORT_SSE,
            session_value=session_key,
            access_token=access_token,
            arg_keys=safe_arg_keys(params.arguments),
            **_request_telemetry_context(ctx),
        ) as op:
            result = enforce_response_ceiling(
                await downstream.get_prompt(params.name, params.arguments)
            )
            op.record_success(result)
            return result

    async def list_resources(ctx, params) -> types.ListResourcesResult:
        await still_allowed(listing=True)
        result = await _list_resources_helper(downstream.list_resources)
        resources = (
            list(result.resources) if hasattr(result, "resources") else list(result)
        )
        return types.ListResourcesResult(resources=resources)

    async def read_resource(
        ctx, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        await still_allowed()
        with mcp_operation_span(
            method=MCP_METHOD_RESOURCES_READ,
            transport=TRANSPORT_SSE,
            session_value=session_key,
            access_token=access_token,
            **_request_telemetry_context(ctx),
        ) as op:
            result = enforce_response_ceiling(
                await downstream.read_resource(params.uri)
            )
            op.record_success(result)
            return result

    return {
        "on_list_tools": list_tools,
        "on_call_tool": call_tool,
        "on_list_prompts": list_prompts,
        "on_get_prompt": get_prompt,
        "on_list_resources": list_resources,
        "on_read_resource": read_resource,
    }


def _build_proxy_server(
    downstream,
    access_token: Optional[str],
    incoming_headers: Optional[dict[str, str]],
    session_key: Optional[str],
    group: Optional[str] = None,
) -> Server:
    """Create an MCP Server whose handlers proxy to *downstream*."""
    handlers = _build_proxy_handlers(
        downstream, access_token, incoming_headers, session_key, group
    )
    return Server(SERVICE_NAME, **handlers)


# ---------------------------------------------------------------------------
# ASGI apps  (callable classes so Starlette uses them as raw ASGI apps
# instead of wrapping them with request_response)
# ---------------------------------------------------------------------------


class _SSEConnectionApp:
    """``GET /sse`` – establish SSE connection and run proxy MCP server."""

    def __init__(self, transport: Optional[SseServerTransport] = None):
        self.transport = transport or sse_transport

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return

        request = Request(scope, receive, send)
        access_token = _extract_access_token(request)
        group = request.query_params.get("group")
        incoming_headers = dict(request.headers)

        # Bridge-level authorization boundary (BRIDGE_REQUIRED_GROUPS): reject
        # before the SSE stream opens so the client gets a proper HTTP status.
        try:
            await ensure_caller_in_required_groups(access_token)
            await enforce_connection_policy(access_token)
        except CallerNotAuthorizedError as exc:
            logger.warning(f"[MCP-SSE] Connection rejected: {exc.detail}")
            resp = Response(exc.detail, status_code=exc.status_code)
            await resp(scope, receive, send)
            return

        # Validate group access *before* opening the SSE stream so we can
        # return a proper HTTP error response.
        if group and access_token:
            from app.oauth.user_info import get_data_access_manager

            data_manager = get_data_access_manager()
            try:
                data_manager.resolve_data_resource(access_token, group)
            except PermissionError as exc:
                logger.warning(f"[MCP-SSE] Group access denied: {exc}")
                resp = Response(f"Access denied: {exc}", status_code=403)
                await resp(scope, receive, send)
                return
            except AssertionError as exc:
                logger.error(f"[MCP-SSE] Group access assertion error: {exc}")
                resp = Response("Invalid group or token", status_code=400)
                await resp(scope, receive, send)
                return

        logger.info(f"[MCP-SSE] New SSE connection. Group: {group}")

        session_key = session_storage_key(f"sse-proxy:{time.time_ns()}")

        def open_stream():
            return self.transport.connect_sse(scope, receive, send)

        def open_downstream():
            return mcp_session(
                access_token=access_token,
                requested_group=group,
                incoming_headers=incoming_headers,
                session_key=session_key,
            )

        async def serve(streams, downstream):
            proxy = _build_proxy_server(
                downstream, access_token, incoming_headers, session_key, group
            )
            await proxy.run(*streams, proxy.create_initialization_options())

        stream_opened = False
        try:
            if admission.may_refuse():
                # The stream answers 200, after which a refusal could only cut
                # it off. So the server starts first, and a refusal is a 503.
                async with open_downstream() as downstream:
                    stream_opened = True
                    async with open_stream() as streams:
                        await serve(streams, downstream)
            else:
                async with open_stream() as streams:
                    stream_opened = True
                    async with open_downstream() as downstream:
                        await serve(streams, downstream)
        except Exception as exc:
            # Session errors can wrap downstream content; keep them sanitized.
            log_sanitized_exception(logger, "[MCP-SSE]", exc)
            if not stream_opened:
                failure = find_exception_in_exception_groups(exc, HTTPException)
                resp = JSONResponse(
                    {"detail": failure.detail if failure else "Internal server error"},
                    status_code=failure.status_code if failure else 500,
                    headers=failure.headers if failure else None,
                )
                await resp(scope, receive, send)


class _SSEMessagesApp:
    """``POST /sse/messages`` – JSON-RPC message channel."""

    def __init__(self, transport: Optional[SseServerTransport] = None):
        self.transport = transport or sse_transport

    async def __call__(self, scope, receive, send):
        await self.transport.handle_post_message(scope, receive, send)


# ---------------------------------------------------------------------------
# Route factory
# ---------------------------------------------------------------------------


def _routes_for_base(base: str) -> list[Route]:
    base = (base or "").rstrip("/")
    transport = SseServerTransport(f"{base}/sse/messages")
    return [
        Route(f"{base}/sse", endpoint=_SSEConnectionApp(transport)),
        Route(
            f"{base}/sse/messages",
            endpoint=_SSEMessagesApp(transport),
            methods=["POST"],
        ),
    ]


def get_sse_proxy_routes() -> list[Route]:
    """Return Starlette routes for the MCP SSE proxy."""
    if is_multi_server_mode():
        routes: list[Route] = []
        for server in configured_servers():
            routes.extend(_routes_for_base(server.base_path))
        return routes
    return _routes_for_base(MCP_BASE_PATH)
