import base64
import logging
import io
import re
from app.memory_scope import calling_tool
from app.vars import (
    EFFECT_TOOLS,
    MCP_BASE_PATH,
    SESSION_FIELD_NAME,
    TGI_ENABLED,
    APP_CONVERSATIONAL_UI_ENABLED,
    DRY_RUN_HEADER_NAME,
    DRY_RUN_SIMULATE_HEADER_NAME,
    SIMULATED_HEADER_NAME,
)
from fastapi import (
    APIRouter,
    HTTPException,
    Header,
    Cookie,
    Query,
    Request,
    Depends,
    Response,
)
from fastapi.responses import (
    JSONResponse,
    StreamingResponse,
    HTMLResponse,
    Response,
)
from typing import Optional, Dict
from pydantic import BaseModel
import uuid
import os

from app.utils.traced_requests import traced_request
from app.utils.probe_tracing import untraced
from app.utils.mcp_operation import (
    MCP_METHOD_PROMPTS_GET,
    MCP_METHOD_RESOURCES_READ,
    MCP_METHOD_TOOLS_CALL,
    TRANSPORT_REST,
    classify_error_result,
    classify_error_text,
    retryable_typed_error,
    transient_status_error,
    log_sanitized_exception,
    mcp_operation_span,
    safe_arg_keys,
)
from app.utils.structured_text_parser import structured_from_text_content
from app.utils import mcp_fields
from app.session import (
    MCPLocalSessionTask,
    mcp_session,
    try_get_session_id,
    session_id,
    build_mcp_client_strategy,
)
from app.session_manager import mcp_session_context, session_manager
from app import vars as app_vars
from app.multi_server import (
    current_base_path,
    current_effect_tools,
    current_sessionless,
    is_multi_server_mode,
    session_cookie_name,
    session_storage_key,
)
from app.session_manager.trace_query_tools import with_trace_query_tools
from app.session_manager.session_context import (
    cached_mapped_tools,
    close_idle_sessions,
    preflight_caller,
    ResponseTooLargeError,
    store_tool_listing,
    tool_listing_cacheable,
    tools_cache_ttl_seconds,
    ToolPolicyDeniedError,
    map_tools,
)
from app.elicitation import (
    ElicitationRequiredError,
    InvalidUserFeedbackError,
    UnsupportedElicitationSchemaError,
    get_elicitation_coordinator,
)
from .oauth.user_info import (
    CallerNotAuthorizedError,
    ensure_caller_in_required_groups,
    get_data_access_manager,
)
from app.oauth import scope_rejection
from app.oauth.connection_policy import (
    enforce_connection_policy,
    record_connection_code,
)
from opentelemetry import trace
from .oauth.token_exchange import (
    ProviderNotConnectedError,
    ProviderTokenExpiredError,
    UserLoggedOutException,
)
from .oauth.token_dependency import get_access_token
from .utils import mask_token, token_fingerprint

# Typed X-Inxm-Connection-Code on the 401 when the person's linked provider
# token expired and could not be renewed: they need to reconnect that
# provider, not sign in to the platform again.
PROVIDER_TOKEN_EXPIRED_CODE = "provider_token_expired"


def _unauthorized(error: UserLoggedOutException) -> HTTPException:
    if isinstance(error, ProviderNotConnectedError):
        # Signed in to the platform, but never linked to the provider: the
        # same typed answer as an upstream that wants the account connected.
        record_connection_code(UPSTREAM_AUTH_REQUIRED)
        return HTTPException(
            status_code=401,
            detail={
                "error": UPSTREAM_AUTH_REQUIRED,
                "message": error.message,
                "provider": error.provider_alias,
            },
        )
    if isinstance(error, ProviderTokenExpiredError):
        record_connection_code(PROVIDER_TOKEN_EXPIRED_CODE)
    return HTTPException(status_code=401, detail=error.message)


from .utils.exception_logging import (
    find_exception_in_exception_groups,
    log_exception_with_details,
)
from .tgi.routes import router as tgi_router
from .tgi.tool_dry_run.tool_response import (
    dry_run_tool_result,
    resolve_dry_run_effect_call,
)
from .app_facade.generated_app_tools import with_generated_ui_tools
from .app_facade.route import router as app_facade_router
from app.well_known.oauth_metadata import router as oauth_metadata_router
from app.sse.routes import router as sse_router
from .session.upstream_auth import UPSTREAM_AUTH_REQUIRED

router = APIRouter()
sessions = session_manager()

logger = logging.getLogger("uvicorn.error")
_USER_FEEDBACK_KEY_RE = re.compile(r"^_?user_feedback$", re.IGNORECASE)

# A tool that ran and returned isError is not a bridge fault. Reporting it as
# 4xx lets callers distinguish "this request will never succeed" from "the
# bridge is unhealthy, retrying may help".
HTTP_STATUS_TOOL_EXECUTION_ERROR = 422

# An upstream service the tool depends on did not answer in time. Unlike a
# tool execution error this is transient, so it must stay in the 5xx class
# that callers treat as retryable.
HTTP_STATUS_TOOL_UPSTREAM_TIMEOUT = 504

HTTP_STATUS_TOOL_RETRYABLE_ERROR = 503
RETRY_AFTER_SECONDS = "5"

tracer = trace.get_tracer(__name__)

if MCP_BASE_PATH and not is_multi_server_mode():
    router.prefix = MCP_BASE_PATH
    logger.info(f"Using MCP_BASE_PATH: {MCP_BASE_PATH}")
elif is_multi_server_mode():
    logger.info("Using MCP_SERVERS multi-server routing")
else:
    logger.info("No MCP_BASE_PATH set, using root path")


def _error_detail(result) -> object:
    """The failed result as the HTTP error's detail: the envelope itself, so a caller reads the typed payload as JSON."""
    if isinstance(result, dict):
        return result
    if isinstance(result, BaseModel):
        return mcp_fields.dump(result)
    return str(result)


def _extract_request_headers(request: Request) -> dict[str, str]:
    """Extract headers from the incoming request as a dictionary."""
    return dict(request.headers)


def _pop_user_feedback(args: Optional[dict]) -> tuple[Optional[dict], Optional[str]]:
    if not isinstance(args, dict):
        return args, None
    out = dict(args)
    feedback = None
    for key in list(out.keys()):
        if _USER_FEEDBACK_KEY_RE.match(str(key)):
            feedback = out.pop(key)
            break
    if isinstance(feedback, str):
        feedback = feedback.strip()
    if not feedback:
        feedback = None
    return out, feedback


@router.get("/")
async def home():
    result = {
        "message": "Welcome to the Enterprise MCP Bridge",
        "urls": {
            "list_resources": "/resources",
            "get_resource_details": "/resources/{resource_name}",
            "list_prompts": "/prompts",
            "list_tools": "/tools",
            "sse session": "/sse",
            "get_tool_details": "/tools/{tool_name}",
            "[POST] run_tool": "/tools/{tool_name}",
            "[POST] run_tool - single call streaming": "/tools/{tool_name}/stream",
            "[POST] run_prompt": "/prompts/{prompt_name}",
            "[POST] start_session": "/session/start",
            "[POST] close_session": "/session/close",
        },
    }
    # if tgi is enabled, provide the TGI endpoints
    if TGI_ENABLED:
        result["urls"][
            "[POST] text_generation conversation"
        ] = "/tgi/v1/chat/completions"
        result["urls"]["[POST] text_generation a2a"] = "/tgi/v1/a2a"
    if APP_CONVERSATIONAL_UI_ENABLED:
        result["urls"]["conversational_ui"] = "/app/_generated/start"
    return result


@router.get("/healthz/child")
async def healthz_child():
    """Startup-probe target proving the child MCP server actually works.

    Opens a fresh anonymous MCP session and lists tools — the two steps that
    fail when inline-code deps are wrong. Pass/fail only: the child's
    traceback already lands in pod logs, so no stderr plumbing here.
    """
    try:
        # Probe-only session: keep its MCP initialize/tools/list spans out
        # of the trace store (the HTTP span is excluded in server.py).
        with untraced():
            async with mcp_session(anon=True) as session:
                # The bridge's own tools too: this list may answer `GET /tools`.
                tools = await with_generated_ui_tools(
                    with_trace_query_tools(session), None
                ).list_tools()
    except Exception as e:
        log_exception_with_details(logger, "[Healthz-Child]", e)
        raise HTTPException(
            status_code=503,
            detail="child MCP server failed to start or list tools",
        )
    # list_tools() returns either a container with `.tools` or an iterable
    # directly (see session_context._to_tool_list). Anything else must fail
    # the probe rather than count as zero tools and go green.
    raw_tools = getattr(tools, "tools", tools)
    try:
        tool_count = len(list(raw_tools)) if raw_tools is not None else 0
    except TypeError:
        logger.error(
            "[Healthz-Child] Unexpected list_tools result shape: %r", type(tools)
        )
        raise HTTPException(
            status_code=503,
            detail="child MCP server returned a malformed tools list",
        )
    # A new pod then answers its first tool listing without another start.
    store_tool_listing(tools)
    return {"status": "ok", "tools": tool_count}


@router.get("/resources")
async def list_resources(
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        incoming_headers = _extract_request_headers(request)
        with traced_request(
            tracer,
            operation="list_resources",
            session_value=x_inxm_mcp_session,
            group=group,
            start_message=f"[Resources] Listing resources. Session: {x_inxm_mcp_session}, Group: {group}",
        ):
            async with mcp_session_context(
                sessions, x_inxm_mcp_session, access_token, group, incoming_headers
            ) as session:
                result = await session.list_resources()
                logger.debug(
                    "[Resources] Resources listed. Session: %s",
                    token_fingerprint(x_inxm_mcp_session),
                )
                return result
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Resources] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        log_sanitized_exception(logger, "[Session]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


class ReadResourceBody(BaseModel):
    uri: str


@router.post("/resources/read")
async def read_resource(
    body: ReadResourceBody,
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    """A resource by URI, as the protocol answers it: contents with their ``_meta``.

    Unlike the lookup by name, it also reads resources the server does not
    list, as MCP Apps servers may leave their ``ui://`` resources out.
    """
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        with mcp_operation_span(
            method=MCP_METHOD_RESOURCES_READ,
            transport=TRANSPORT_REST,
            session_value=x_inxm_mcp_session,
            access_token=access_token,
            group=group,
        ) as op:
            async with mcp_session_context(
                sessions,
                x_inxm_mcp_session,
                access_token,
                group,
                _extract_request_headers(request),
            ) as session:
                result = await session.read_resource(body.uri)
            op.record_success(result)
            return JSONResponse(mcp_fields.dump(result, mode="json", exclude_none=True))
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Resources] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except ResponseTooLargeError as e:
        raise HTTPException(status_code=HTTP_STATUS_TOOL_EXECUTION_ERROR, detail=str(e))
    except Exception as e:
        log_sanitized_exception(logger, "[Resources]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/resources/{resource_name}")
async def get_resource_details(
    resource_name: str,
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        incoming_headers = _extract_request_headers(request)
        with mcp_operation_span(
            method=MCP_METHOD_RESOURCES_READ,
            target=resource_name,
            transport=TRANSPORT_REST,
            session_value=x_inxm_mcp_session,
            access_token=access_token,
            group=group,
        ) as op:
            async with mcp_session_context(
                sessions, x_inxm_mcp_session, access_token, group, incoming_headers
            ) as session:
                result = await session.list_resources()
                # find the resource with the given name
                logger.debug(f"Looking for resource: {resource_name}")
                result = next(
                    (res for res in result.resources if res.name == resource_name), None
                )
                logger.debug(
                    "[Resource-Details] Resource details retrieved. Session: %s",
                    token_fingerprint(x_inxm_mcp_session),
                )
                if result is None:
                    raise HTTPException(status_code=404, detail="Resource not found")
                resource = await session.read_resource(result.uri)
                if resource is None:
                    raise HTTPException(status_code=404, detail="Resource not found")
                if resource.contents is None:
                    raise HTTPException(status_code=404, detail="Resource is empty")
                op.record_success(resource)
                resource = resource.contents[0]
                # Resource bodies are sensitive content; only the mime type
                # may be logged.
                mime_type = mcp_fields.mime_type(resource) or "text/plain"
                logger.info(
                    "[Resource-Details] Resource retrieved: %s (%s)",
                    resource_name,
                    mime_type,
                )
                if hasattr(resource, "blob"):
                    blob = resource.blob
                else:
                    blob = None
                if hasattr(resource, "text"):
                    text = resource.text or ""
                else:
                    text = ""
                if blob is not None:
                    # BlobResourceContents carries the bytes base64-encoded, the
                    # way the protocol sends them; the caller gets the file, not
                    # its encoding. Bytes and file-like blobs pass through.
                    if isinstance(blob, str):
                        return Response(
                            content=base64.b64decode(blob), media_type=mime_type
                        )
                    if isinstance(blob, bytes):
                        return Response(content=blob, media_type=mime_type)
                    return StreamingResponse(blob, media_type=mime_type)
                elif mime_type == "text/html":
                    return HTMLResponse(content=text, media_type=mime_type)
                elif text:
                    return Response(content=text, media_type=mime_type)
                else:
                    return Response(status_code=204)

    except ResponseTooLargeError as e:
        # Deterministic for this call; the oversized content is never relayed.
        raise HTTPException(status_code=HTTP_STATUS_TOOL_EXECUTION_ERROR, detail=str(e))
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Resource-Details] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        # Resource bodies and downstream error messages are sensitive; only
        # sanitized exception details reach the logs on this path.
        log_sanitized_exception(logger, "[Resource-Details]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/prompts")
async def list_prompts(
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        incoming_headers = _extract_request_headers(request)
        with traced_request(
            tracer,
            operation="list_prompts",
            session_value=x_inxm_mcp_session,
            group=group,
            start_message=f"[Prompts] Listing prompts. Session: {x_inxm_mcp_session}, Group: {group}",
        ):
            async with mcp_session_context(
                sessions, x_inxm_mcp_session, access_token, group, incoming_headers
            ) as session:
                result = await session.list_prompts()
                logger.debug(
                    mask_token(
                        f"[Prompts] Prompts listed. Session: {x_inxm_mcp_session}",
                        x_inxm_mcp_session,
                    )
                )
                return result
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Prompts] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        log_sanitized_exception(logger, "[Session]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/tools")
async def list_tools(
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        incoming_headers = _extract_request_headers(request)
        with traced_request(
            tracer,
            operation="list_tools",
            session_value=x_inxm_mcp_session,
            group=group,
            start_message=f"[Tools] Listing tools. Session: {x_inxm_mcp_session}, Group: {group}",
        ):

            async def fetch_tools():
                async with mcp_session_context(
                    sessions,
                    x_inxm_mcp_session,
                    access_token,
                    group,
                    incoming_headers,
                    listing=True,
                ) as session:
                    return await session.list_tools()

            if tool_listing_cacheable(x_inxm_mcp_session, group, incoming_headers):
                # A cached list skips the session context, not its caller gates.
                await preflight_caller(access_token, listing=True)
                result = await cached_mapped_tools(
                    fetch_tools, tools_cache_ttl_seconds()
                )
            else:
                # Map tools for client response (apply header mapping and pruning)
                result = map_tools(await fetch_tools())
            logger.debug(
                "[Tools] Tools listed. Session: %s",
                token_fingerprint(x_inxm_mcp_session),
            )
            return result
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Tools] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        log_sanitized_exception(logger, "[Tools]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/tools/{tool_name}")
async def get_tool_details(
    tool_name: str,
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(x_inxm_mcp_session_header, x_inxm_mcp_session_cookie),
            access_token,
        )
        incoming_headers = _extract_request_headers(request)
        with traced_request(
            tracer,
            operation="get_tool_details",
            session_value=x_inxm_mcp_session,
            group=group,
            start_message=f"[Tool-Details] Getting tool details. Session: {x_inxm_mcp_session}, Group: {group}",
        ):
            async with mcp_session_context(
                sessions,
                x_inxm_mcp_session,
                access_token,
                group,
                incoming_headers,
                listing=True,
            ) as session:
                tools = await session.list_tools()
                result = map_tools(tools)
                # find the tool with the given name
                result = next(
                    (tool for tool in result if tool.get("name") == tool_name), None
                )
                logger.debug(
                    "[Tool-Details] Tool details retrieved. Session: %s",
                    token_fingerprint(x_inxm_mcp_session),
                )
                if result is None:
                    raise HTTPException(status_code=404, detail="Tool not found")
                return result
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Tool-Details] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        log_exception_with_details(logger, "[Tool-Details]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


def _require_memory_scope(request: Request) -> None:
    if not request.headers.get("x-inxm-memory-scope"):
        raise HTTPException(400, "Scoped memory endpoint requires a scope assertion")


@router.post("/memory/tools/{tool_name}", dependencies=[Depends(_require_memory_scope)])
@router.post("/tools/{tool_name}")
async def run_tool(
    tool_name: str,
    request: Request,
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    x_inxm_dry_run: Optional[str] = Header(None, alias=DRY_RUN_HEADER_NAME),
    x_inxm_dry_run_simulate: Optional[str] = Header(
        None, alias=DRY_RUN_SIMULATE_HEADER_NAME
    ),
    access_token: Optional[str] = Depends(get_access_token),
    args: Optional[Dict] = None,
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
    response: Response = None,
):
    # The memory scope decision needs the tool: a removed person's memory
    # accepts one tool only (app/memory_scope.py).
    with calling_tool(tool_name):
        return await _run_tool(
            tool_name,
            request,
            x_inxm_mcp_session_header,
            x_inxm_mcp_session_cookie,
            x_inxm_dry_run,
            access_token,
            args,
            group,
            x_inxm_dry_run_simulate,
            response,
        )


async def _run_tool(
    tool_name: str,
    request: Request,
    x_inxm_mcp_session_header: Optional[str],
    x_inxm_mcp_session_cookie: Optional[str],
    x_inxm_dry_run: Optional[str],
    access_token: Optional[str],
    args: Optional[Dict],
    group: Optional[str],
    x_inxm_dry_run_simulate: Optional[str] = None,
    response: Optional[Response] = None,
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(
                x_inxm_mcp_session_header,
                x_inxm_mcp_session_cookie,
                args.get("inxm-session", None) if args else None,
            ),
            access_token,
        )
        if args and "inxm-session" in args:
            args = dict(args)
            args.pop("inxm-session")
        args, user_feedback = _pop_user_feedback(args)
        if user_feedback:
            if not x_inxm_mcp_session:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "feedback_requires_session",
                        "detail": "User feedback resume requires a persistent MCP session id.",
                    },
                )
            coordinator = get_elicitation_coordinator()
            if not coordinator.submit_feedback(
                session_storage_key(x_inxm_mcp_session), user_feedback
            ):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "feedback_not_expected",
                        "detail": "No pending elicitation found for this session.",
                    },
                )
        incoming_headers = _extract_request_headers(request)
        logger.info(
            "[Tool-Call] Tool call: %s, Session: %s, Group: %s, Arg keys: %s",
            tool_name,
            token_fingerprint(x_inxm_mcp_session),
            group,
            safe_arg_keys(args),
        )
        with mcp_operation_span(
            method=MCP_METHOD_TOOLS_CALL,
            target=tool_name,
            transport=TRANSPORT_REST,
            session_value=x_inxm_mcp_session,
            access_token=access_token,
            group=group,
            arg_keys=safe_arg_keys(args),
        ) as op:
            async with mcp_session_context(
                sessions, x_inxm_mcp_session, access_token, group, incoming_headers
            ) as session:
                dry_run, listed_tools = await resolve_dry_run_effect_call(
                    session,
                    x_inxm_dry_run,
                    tool_name,
                    current_effect_tools(EFFECT_TOOLS),
                    x_inxm_dry_run_simulate,
                )
                if dry_run:
                    result = await dry_run_tool_result(
                        session, tool_name, args or {}, tools=listed_tools
                    )
                    if response is not None:
                        response.headers[SIMULATED_HEADER_NAME] = "true"
                else:
                    result = await session.call_tool(tool_name, args, access_token)

            is_error = mcp_fields.is_error(result)
            if not is_error:
                if mcp_fields.has_structured_content(result):
                    logger.info(
                        f"[Tool-Call] Result for tool {tool_name} already has structuredContent. Skipping parsing."
                    )
                else:
                    parsed = structured_from_text_content(result)
                    if parsed is not None:
                        mcp_fields.set_structured_content(result, parsed)
                op.record_success(result)
            else:
                op.record_error_result(classify_error_result(result), result)

        logger.info(
            "[Tool-Call] Tool %s called. isError=%s items=%s",
            tool_name,
            is_error,
            len(mcp_fields.content(result)),
        )
        if is_error:
            error_text = mcp_fields.first_text(result)
            if "Unknown tool" in error_text:
                logger.info(f"[Tool-Call] Tool not found: {tool_name}")
                raise HTTPException(status_code=404, detail=_error_detail(result))
            if "validation error" in error_text:
                logger.info(
                    f"[Tool-Call] Tool called with invalid parameters: {tool_name}."
                )
                raise HTTPException(status_code=400, detail=_error_detail(result))

            # A transient status is only an observation, not the tool's word that
            # a retry is safe: a write may have gone through before the error.
            if retryable_typed_error(result) or (
                getattr(result, "read_only", False) and transient_status_error(result)
            ):
                logger.warning(f"[Tool-Call] Retryable error from tool {tool_name}")
                raise HTTPException(
                    status_code=HTTP_STATUS_TOOL_RETRYABLE_ERROR,
                    detail=_error_detail(result),
                    headers={"Retry-After": RETRY_AFTER_SECONDS},
                )

            # Timeouts are transient: the same call may succeed on retry, so
            # they must not fall into the terminal 4xx bucket below. FastMCP
            # flattens the exception class to prose, so the text is all we
            # have to classify on.
            if "timed out" in error_text.lower():
                logger.warning(f"[Tool-Call] Upstream timeout in tool {tool_name}")
                raise HTTPException(
                    status_code=HTTP_STATUS_TOOL_UPSTREAM_TIMEOUT,
                    detail=_error_detail(result),
                )

            # The provider refused for a missing permission: the person can fix
            # that by reconnecting, so say so in a typed 403.
            scope_missing = scope_rejection.detect(result, tool_name)
            if scope_missing is not None:
                record_connection_code(scope_rejection.SCOPE_MISSING_CODE)
                return JSONResponse(status_code=403, content=scope_missing)

            # The tool ran and rejected the request; the bridge itself is healthy.
            # 4xx keeps callers from retrying a failure that cannot succeed.
            logger.error(f"[Tool-Call] Error in tool {tool_name}")
            raise HTTPException(
                status_code=HTTP_STATUS_TOOL_EXECUTION_ERROR,
                detail=_error_detail(result),
            )
        return result
    except ToolPolicyDeniedError:
        # Hidden tools must be indistinguishable from missing ones, and the
        # rejection happens before any downstream contact.
        raise HTTPException(status_code=404, detail="Tool not found")
    except ResponseTooLargeError as e:
        # Deterministic for this call, so it belongs in the terminal 4xx
        # bucket; the oversized content itself is never relayed.
        raise HTTPException(status_code=HTTP_STATUS_TOOL_EXECUTION_ERROR, detail=str(e))
    except ElicitationRequiredError as e:
        raise HTTPException(status_code=409, detail=e.to_client_payload())
    except InvalidUserFeedbackError as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_feedback",
                "detail": str(e),
                "elicitation": e.payload,
            },
        )
    except UnsupportedElicitationSchemaError as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unsupported_elicitation_schema",
                "detail": str(e),
                "elicitation": e.payload,
            },
        )
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Tool-Call] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        # Downstream exception messages can embed request/response content,
        # so only sanitized details reach the logs on this path.
        log_sanitized_exception(logger, "[Tool-Call]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/prompts/{prompt_name}")
async def run_prompt(
    prompt_name: str,
    request: Request,
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
    access_token: Optional[str] = Depends(get_access_token),
    args: Optional[Dict] = None,
    group: Optional[str] = Query(
        None, description="Group name for sessionless group-specific data access"
    ),
):
    try:
        x_inxm_mcp_session = session_id(
            try_get_session_id(
                x_inxm_mcp_session_header,
                x_inxm_mcp_session_cookie,
                args.get("inxm-session", None) if args else None,
            ),
            access_token,
        )
        if args and "inxm-session" in args:
            args = dict(args)
            args.pop("inxm-session")
        incoming_headers = _extract_request_headers(request)
        logger.info(
            "[Prompt-Call] Prompt call: %s, Session: %s, Group: %s, Arg keys: %s",
            prompt_name,
            token_fingerprint(x_inxm_mcp_session),
            group,
            safe_arg_keys(args),
        )
        with mcp_operation_span(
            method=MCP_METHOD_PROMPTS_GET,
            target=prompt_name,
            transport=TRANSPORT_REST,
            session_value=x_inxm_mcp_session,
            access_token=access_token,
            group=group,
            arg_keys=safe_arg_keys(args),
        ) as op:
            async with mcp_session_context(
                sessions, x_inxm_mcp_session, access_token, group, incoming_headers
            ) as session:
                result = await session.call_prompt(prompt_name, args)

            if mcp_fields.is_error(result):
                # RunPromptResult carries its error text in `description`.
                op.record_error_result(
                    classify_error_text(result.description or ""), result
                )
            else:
                op.record_success(result)

        logger.info(
            "[Prompt-Call] Prompt %s called. isError=%s",
            prompt_name,
            mcp_fields.is_error(result),
        )
        if mcp_fields.is_error(result):
            # RunPromptResult has no `content` field — its error text lives in
            # `description`. Reading `content` here raised AttributeError and
            # collapsed every prompt failure into a generic 500.
            error_text = result.description or ""
            if "Unknown prompt" in error_text:
                logger.info(f"[Prompt-Call] Prompt not found: {prompt_name}")
                raise HTTPException(status_code=404, detail=_error_detail(result))
            if "validation error" in error_text:
                logger.info(
                    f"[Prompt-Call] Prompt called with invalid parameters: {prompt_name}."
                )
                raise HTTPException(status_code=400, detail=_error_detail(result))

            logger.error(f"[Prompt-Call] Error in prompt {prompt_name}")
            raise HTTPException(status_code=500, detail=_error_detail(result))
        return result
    except ResponseTooLargeError as e:
        # Deterministic for this call; the oversized content is never relayed.
        raise HTTPException(status_code=HTTP_STATUS_TOOL_EXECUTION_ERROR, detail=str(e))
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Prompt-Call] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        # Downstream exception messages can embed request/response content,
        # so only sanitized details reach the logs on this path.
        log_sanitized_exception(logger, "[Prompt-Call]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/session/start")
async def start_session(
    request: Request,
    access_token: Optional[str] = Depends(get_access_token),
    group: Optional[str] = Query(
        None, description="Group name for group-specific data access"
    ),
):
    try:
        with tracer.start_as_current_span("start_session") as span:
            # Same bridge-level authorization boundary as mcp_session_context:
            # a persistent session must not be creatable by callers outside
            # BRIDGE_REQUIRED_GROUPS.
            try:
                await ensure_caller_in_required_groups(access_token)
                await enforce_connection_policy(access_token)
            except CallerNotAuthorizedError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)
            x_inxm_mcp_session = session_id(str(uuid.uuid4()), access_token)
            # Session values embed the caller's access token; only a
            # fingerprint may become a span attribute.
            span.set_attribute("session.id", token_fingerprint(x_inxm_mcp_session))
            if group:
                span.set_attribute("session.group", group)

            # Validate group access if specified
            if group:
                data_manager = get_data_access_manager()
                try:
                    # This will raise PermissionError if user doesn't have access
                    data_manager.resolve_data_resource(access_token, group)
                    logger.info(f"Group access validated for user, group: {group}")
                except AssertionError as e:
                    logger.error(f"Group access assertion error: {str(e)}")
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid group or token",
                    )
                except PermissionError as e:
                    logger.warning(f"Group access denied: {str(e)}")
                    raise HTTPException(
                        status_code=403,
                        detail=f"Access denied to group '{group}': {str(e)}",
                    )

            try:
                strategy = build_mcp_client_strategy(
                    access_token=access_token,
                    requested_group=group,
                    session_key=session_storage_key(x_inxm_mcp_session),
                    incoming_headers=_extract_request_headers(request),
                )
            except ValueError as exc:
                logger.error(f"[Session] Invalid MCP configuration: {exc}")
                raise HTTPException(status_code=400, detail=str(exc))

            if current_sessionless(app_vars.MCP_SESSIONLESS):
                # Every call opens its own transient downstream session; the id is
                # only returned so clients that always start a session keep working.
                logger.debug("[Session] Sessionless mode: no session task started")
            else:
                await close_idle_sessions(sessions)
                mcp_task = MCPLocalSessionTask(strategy)
                mcp_task.start()
                # Only a session whose server is up is handed out; a refused
                # start (503 + Retry-After) reaches the client as such.
                await mcp_task.wait_started()
                sessions.set(session_storage_key(x_inxm_mcp_session), mcp_task)

            session_info = {SESSION_FIELD_NAME: x_inxm_mcp_session}
            if group:
                session_info["group"] = group

            logger.debug(
                "[Session] New session started: %s for group: %s",
                token_fingerprint(x_inxm_mcp_session),
                group,
            )
            response = JSONResponse(content=session_info)
            cookie_path = current_base_path("/") if is_multi_server_mode() else "/"
            response.set_cookie(
                key=session_cookie_name(SESSION_FIELD_NAME),
                value=x_inxm_mcp_session,
                path=cookie_path,
                httponly=True,
                samesite="lax",
                secure=(
                    True
                    if os.environ.get("HTTPS_ENABLED", "false").lower() == "true"
                    else False
                ),
            )
            return response
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Tool-Call] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        # Handle TaskGroup exceptions with multiple sub-exceptions
        log_sanitized_exception(logger, "[Session]", e)
        child_http_exception = find_exception_in_exception_groups(e, HTTPException)
        if child_http_exception:
            raise child_http_exception
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/session/close")
async def close_session(
    access_token: Optional[str] = Depends(get_access_token),
    x_inxm_mcp_session_header: Optional[str] = Header(None, alias=SESSION_FIELD_NAME),
    x_inxm_mcp_session_cookie: Optional[str] = Cookie(None, alias=SESSION_FIELD_NAME),
):
    try:
        with tracer.start_as_current_span("close_session") as span:
            x_inxm_mcp_session = session_id(
                try_get_session_id(
                    x_inxm_mcp_session_header, x_inxm_mcp_session_cookie
                ),
                access_token,
            )
            span.set_attribute("session.id", token_fingerprint(x_inxm_mcp_session))
            if x_inxm_mcp_session is None:
                logger.warning("[Session] Session header missing on close.")
                raise HTTPException(status_code=400, detail="Session header missing")
            if current_sessionless(app_vars.MCP_SESSIONLESS):
                return {"status": "closed"}
            mcp_task = sessions.pop(session_storage_key(x_inxm_mcp_session), None)
            if not mcp_task:
                logger.warning(
                    mask_token(
                        f"[Session] Session not found on close: {x_inxm_mcp_session}",
                        x_inxm_mcp_session,
                    )
                )
                raise HTTPException(status_code=404, detail="Session not found")
            await mcp_task.stop()
            logger.debug(
                mask_token(
                    f"[Session] Session closed: {x_inxm_mcp_session}",
                    x_inxm_mcp_session,
                )
            )
            return {"status": "closed"}
    except HTTPException as e:
        raise e
    except UserLoggedOutException as e:
        logger.warning(f"[Tool-Call] Unauthorized access: {str(e)}")
        raise _unauthorized(e)
    except Exception as e:
        # Handle TaskGroup exceptions with multiple sub-exceptions
        log_sanitized_exception(logger, "[Session]", e)
        raise HTTPException(status_code=500, detail="Internal server error")


# Include TGI router
router.include_router(tgi_router)

# Include OAuth discovery endpoints (RFC 9728 / RFC 8414)
router.include_router(oauth_metadata_router)

# Include app proxy router
router.include_router(app_facade_router)

# Include SSE streaming router for progress updates
router.include_router(sse_router)
