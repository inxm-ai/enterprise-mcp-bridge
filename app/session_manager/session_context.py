import fcntl
import inspect
import json
import logging
import asyncio
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from typing import Optional, Dict, Awaitable, Callable, Any
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import BaseModel, ValidationError
from mcp import types as mcp_types

from app.utils.mcp_operation import is_mcp_error
from app.utils import mcp_fields
from app.utils.exception_logging import upstream_phase
from app.utils.discovery_timeout import with_discovery_deadline, is_discovery_timeout
from app.elicitation import ElicitationRequiredError, InvalidUserFeedbackError
from app.session import MCPSessionBase, mcp_session
from app.session_manager.prompt_helper import list_prompts, call_prompt
from app.session_manager.session_manager import SessionManagerBase
from app.memory_scope import SCOPE_HEADER
from app.models import RunPromptResult, RunToolsResult
from fnmatch import fnmatch
from app.oauth.decorator import decorate_args_with_oauth_token
from app.oauth.credential_headers import is_caller_credential_header
from app.oauth.user_info import (
    CallerNotAuthorizedError,
    ensure_caller_in_required_groups,
    get_data_access_manager,
)
from app.oauth.connection_policy import enforce_connection_policy
from app.utils import mask_token
from app.utils.effect_tools import dry_run_effect
from app.utils.mcp_operation import (
    build_trace_meta,
    downstream_call_kwargs,
    encoded_result_size,
)
from app.vars import (
    EFFECT_TOOLS,
    MCP_MAP_HEADER_TO_INPUT,
    TOOL_OUTPUT_SCHEMAS,
    MCP_BASE_PATH,
    READ_ONLY_TOOLS,
    get_tool_output_schema,
    tool_matches_patterns,
)
from app import vars as app_vars
from app.isolation import PRIVATE_DIR
from app.multi_server import (
    current_base_path,
    current_command,
    current_effect_tools,
    current_env,
    current_forward_access_token,
    current_tool_output_schemas,
    current_remote_url,
    current_tool_filters,
    tools_cache_paths,
    session_storage_key,
    current_sessionless,
    isolation_requested,
)

logger = logging.getLogger("uvicorn.error")

INCLUDE_TOOLS = [t for t in os.environ.get("INCLUDE_TOOLS", "").split(",") if t]
EXCLUDE_TOOLS = [t for t in os.environ.get("EXCLUDE_TOOLS", "").split(",") if t]
TOOLS_CACHE_ENABLED = (
    os.environ.get("MCP_TOOLS_CACHE_ENABLED", "true").lower() == "true"
)


def _default_tools_cache_file() -> str:
    # Isolated children share /tmp with the bridge: keep the cache where
    # they cannot plant or rewrite it (it feeds tool descriptions to agents).
    if isolation_requested():
        PRIVATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(PRIVATE_DIR, 0o700)
        return str(PRIVATE_DIR / "mcp_tools_cache.json")
    return "/tmp/mcp_tools_cache.json"


TOOLS_CACHE_FILE = Path(
    os.environ.get("MCP_TOOLS_CACHE_FILE") or _default_tools_cache_file()
)
TOOLS_CACHE_LOCK_FILE = Path(
    os.environ.get("MCP_TOOLS_CACHE_LOCK_FILE", str(TOOLS_CACHE_FILE) + ".lock")
)
CACHE_VERSION = 1


def tools_cache_ttl_seconds() -> float:
    """How long `GET /tools` may be answered from the cache; 0 (default) never."""
    return app_vars.per_server_float(
        "MCP_TOOLS_CACHE_TTL_SECONDS", app_vars.MCP_TOOLS_CACHE_TTL_SECONDS
    )


def tool_listing_cacheable(
    session: Optional[str],
    group: Optional[str],
    incoming_headers: Optional[dict[str, str]],
) -> bool:
    """Whether this listing may come from, and go to, the tools cache.

    Only a plain sessionless listing of a local server: a remote server, a
    group, a memory scope or a caller credential in the server's environment
    can make the list depend on who asks.
    """
    return (
        tools_cache_ttl_seconds() > 0
        and (session is None or current_sessionless(app_vars.MCP_SESSIONLESS))
        and not group
        and SCOPE_HEADER not in {name.lower() for name in incoming_headers or {}}
        and not current_remote_url(app_vars.MCP_REMOTE_SERVER).strip()
        and not current_env(dict(os.environ)).get("OAUTH_ENV")
    )


def _tool_filters() -> tuple[list[str], list[str]]:
    return current_tool_filters(INCLUDE_TOOLS, EXCLUDE_TOOLS)


def _to_tool_list(tools: Any) -> list:
    """
    Normalize tool container objects to a plain list for downstream use.
    Accepts objects with a `.tools` attribute or an iterable directly.
    """
    if hasattr(tools, "tools"):
        try:
            return list(getattr(tools, "tools"))
        except Exception:
            return []
    try:
        return list(tools or [])
    except Exception:
        return []


async def resilient_list_tools(session) -> mcp_types.ListToolsResult:
    """Discover tools within one deadline, including schema-recovery retries.

    A slow tools/list must report its discovery timeout before the caller's
    whole tool-call request expires. In particular, no tool has run yet, so
    the response must not pretend the vendor rejected the user's login.
    """
    return await with_discovery_deadline(_resilient_list_tools(session))


async def _resilient_list_tools(session) -> mcp_types.ListToolsResult:
    """``list_tools()`` that tolerates individually non-conforming tools.

    SDK v2 validates every tool's ``outputSchema`` in one shot, so a single
    downstream tool whose schema has a non-``object`` root type (or is
    otherwise malformed) fails validation for the *entire* response —
    taking down every other tool's calls and listings with it, even though
    only one tool is actually broken. On that failure, re-fetch the raw,
    unvalidated payload and keep only the tools that individually validate,
    logging and dropping the rest by name.

    A perpetually failing ``list_tools()`` is worse than a bad listing: SDK
    v2's own ``call_tool()`` calls ``list_tools()`` *again*, internally, to
    populate ``ClientSession._tool_output_schemas`` the first time it sees a
    tool, and raises the same way when that lookup fails — so every tool
    call would crash too, not just listings, with no call site of ours in
    the traceback to catch it. Feed the recovered listing through the
    session's own (idempotent) ``_absorb_tool_listing`` so that cache is
    already warm by the time ``call_tool()`` checks it.
    """
    try:
        with upstream_phase("discovery"):
            return await session.list_tools()
    except ValidationError as exc:
        logger.warning(
            "[Tools] list_tools() failed downstream schema validation; "
            "retrying leniently, dropping non-conforming tools: %s",
            exc,
        )
        data: dict[str, Any] = {"method": "tools/list", "params": {}}
        options: dict[str, Any] = {}
        # 2026-07-28 wants the protocol and capabilities on every request.
        stamp = getattr(session, "_stamp", None)
        if stamp is not None:
            stamp(data, options)
        raw = await session._dispatcher.send_raw_request(
            data["method"], data["params"], options
        )
        kept: list[mcp_types.Tool] = []
        for raw_tool in raw.get("tools", None) or []:
            try:
                kept.append(mcp_types.Tool.model_validate(raw_tool))
            except ValidationError:
                logger.warning(
                    "[Tools] Dropping non-conforming tool %r",
                    (
                        raw_tool.get("name", "<unknown>")
                        if isinstance(raw_tool, dict)
                        else "<unknown>"
                    ),
                )
        recovered = mcp_types.ListToolsResult(tools=kept)
        absorb = getattr(session, "_absorb_tool_listing", None)
        if absorb is not None:
            recovered = absorb(recovered, complete=True)
        return recovered


def get_tool_name(tool: Any) -> Optional[str]:
    """Return the tool name from MCP or OpenAI-style tool definitions."""
    if isinstance(tool, dict):
        name = tool.get("name")
        if not name:
            func = tool.get("function") or {}
            name = func.get("name")
        return name

    name = getattr(tool, "name", None)
    if not name and hasattr(tool, "function"):
        name = getattr(getattr(tool, "function"), "name", None)
    return name


class ToolPolicyDeniedError(Exception):
    """A tool call was rejected by the INCLUDE_TOOLS/EXCLUDE_TOOLS policy."""

    def __init__(self, tool_name: str):
        self.tool_name = tool_name
        super().__init__(f"Tool not available: {tool_name}")


def tool_allowed(tool_name: Optional[str]) -> bool:
    """Single policy check shared by discovery (tools/list) and execution.

    Discovery filtering alone is not a boundary: a client can call a hidden
    tool directly, so every execution path must consult this same check.
    """
    if not tool_name:
        return False
    include_tools, exclude_tools = _tool_filters()
    include_match = any(
        matches_pattern(tool_name, pattern) for pattern in include_tools if pattern
    )
    exclude_match = any(
        matches_pattern(tool_name, pattern) for pattern in exclude_tools if pattern
    )
    if include_tools and any(include_tools) and not include_match:
        return False
    if exclude_tools and any(exclude_tools) and exclude_match:
        return False
    return True


def ensure_tool_allowed(tool_name: str) -> None:
    """Fail closed before any downstream contact for disallowed tools."""
    if not tool_allowed(tool_name):
        logger.warning(f"[ToolPolicy] Rejected disallowed tool call: {tool_name}")
        raise ToolPolicyDeniedError(tool_name)


class ResponseTooLargeError(Exception):
    """Downstream response exceeded the configured bridge byte ceiling."""

    def __init__(self, size: int, limit: int):
        self.size = size
        self.limit = limit
        super().__init__(
            f"Downstream response of {size} bytes exceeds the configured "
            f"ceiling of {limit} bytes"
        )


def enforce_response_ceiling(result: Any) -> Any:
    """Reject results larger than MCP_MAX_RESPONSE_BYTES (0 disables).

    Downstream count caps do not bound every serialized response, so the
    bridge enforces its own named byte ceiling. The oversized content is
    dropped, never partially relayed.
    """
    limit = app_vars.per_server_int(
        "MCP_MAX_RESPONSE_BYTES", app_vars.MCP_MAX_RESPONSE_BYTES
    )
    if limit <= 0:
        return result
    size = encoded_result_size(result)
    if size is not None and size > limit:
        raise ResponseTooLargeError(size, limit)
    return result


def filter_tools(tools: Any) -> list:
    """Filter tool definitions using INCLUDE_TOOLS and EXCLUDE_TOOLS rules."""
    tool_list = _to_tool_list(tools)
    filtered = []
    for tool in tool_list:
        name = get_tool_name(tool)
        if not name:
            continue
        allowed = tool_allowed(name)
        include_tools, exclude_tools = _tool_filters()
        logger.debug(
            f"[Tools] Filter check -> Tool: {name}, Allowed: {allowed} - include={include_tools}, exclude={exclude_tools}"
        )
        if allowed:
            filtered.append(tool)
    return filtered


def _cache_signature() -> dict:
    """
    Build a lightweight signature so the tools cache is invalidated when the
    server configuration or filtering changes. This prevents stale tool lists
    (e.g., from earlier tests) from being reused after configuration changes.
    """
    include_tools, exclude_tools = _tool_filters()
    return {
        "include": include_tools,
        "exclude": exclude_tools,
        "map_header_to_input": app_vars.per_server_header_map(MCP_MAP_HEADER_TO_INPUT),
        "tool_output_schemas": current_tool_output_schemas(TOOL_OUTPUT_SCHEMAS),
        "read_only_tools": READ_ONLY_TOOLS,
        "generated_ui_tools": app_vars.generated_ui_tools_enabled(),
        "server": current_command(os.environ.get("MCP_SERVER_COMMAND", ""))
        or current_remote_url(os.environ.get("MCP_REMOTE_SERVER", "")),
    }


def matches_pattern(value, pattern):
    """Check if a value matches a glob-like pattern."""
    return fnmatch(value, pattern)


def with_read_only_hint(name: str, annotations: Any) -> Any:
    """`annotations` with `readOnlyHint` set when READ_ONLY_TOOLS lists `name`."""
    if not tool_matches_patterns(name, READ_ONLY_TOOLS):
        return annotations
    if isinstance(annotations, dict):
        base = dict(annotations)
    elif hasattr(annotations, "model_dump"):
        base = annotations.model_dump(by_alias=True, exclude_none=True)
    else:
        base = {}
    return {**base, "readOnlyHint": True, "destructiveHint": False}


def marked_read_only(tools: Any, name: str) -> bool:
    """Whether tool `name` is explicitly marked read-only, by its server or READ_ONLY_TOOLS.

    A tool the server does not list has no annotations, so only READ_ONLY_TOOLS
    can mark it. EFFECT_TOOLS wins over both.
    """
    tool = next((t for t in _to_tool_list(tools) if get_tool_name(t) == name), None)
    annotations = mcp_fields.read(tool, "annotations", "annotations")
    return (
        dry_run_effect(
            name,
            {"annotations": with_read_only_hint(name, annotations)},
            current_effect_tools(EFFECT_TOOLS),
        )
        is False
    )


def tool_output_schema(tool: Any, name: str) -> Any:
    """The tool's own outputSchema, else the one TOOL_OUTPUT_SCHEMAS configures for `name`."""
    if isinstance(tool, dict):
        schema = tool.get("outputSchema")
        if schema is None:
            schema = (tool.get("function") or {}).get("outputSchema")
    else:
        schema = mcp_fields.output_schema(tool)
        if schema is None and hasattr(tool, "function"):
            schema = getattr(getattr(tool, "function"), "outputSchema", None)
    return schema if schema is not None else get_tool_output_schema(name)


def map_tools(tools):
    """Map tools with INCLUDE_TOOLS and EXCLUDE_TOOLS filters applied."""

    tool_list = filter_tools(tools)
    filtered_tools = []
    for tool in tool_list:
        name = get_tool_name(tool)
        if not name:
            continue
        if isinstance(tool, dict):
            title = tool.get("title")
            description = tool.get("description") or (tool.get("function") or {}).get(
                "description"
            )
            input_schema = tool.get("inputSchema")
            if input_schema is None:
                input_schema = (tool.get("function") or {}).get("parameters")
            annotations = tool.get("annotations")
            meta = tool.get("meta")
        else:
            title = getattr(tool, "title", None)
            description = getattr(tool, "description", None)
            if not description and hasattr(tool, "function"):
                description = getattr(getattr(tool, "function"), "description", None)
            input_schema = mcp_fields.input_schema(tool)
            if input_schema is None and hasattr(tool, "function"):
                input_schema = getattr(getattr(tool, "function"), "parameters", None)
            annotations = getattr(tool, "annotations", None)
            meta = getattr(tool, "meta", None)

        if input_schema is None:
            input_schema = {}
        # make a shallow deepcopy to avoid mutating original tool objects
        try:
            import copy

            input_schema_copy = copy.deepcopy(input_schema)
        except Exception:
            input_schema_copy = input_schema

        if isinstance(input_schema_copy, dict) and input_schema_copy.get("properties"):
            props = input_schema_copy.get("properties", {})
            mapped = app_vars.per_server_header_map(MCP_MAP_HEADER_TO_INPUT)
            for input_prop in list(props.keys()):
                if input_prop in mapped:
                    props.pop(input_prop, None)
                    required = input_schema_copy.get("required")
                    if isinstance(required, list) and input_prop in required:
                        input_schema_copy["required"] = [
                            r for r in required if r != input_prop
                        ]
            if not input_schema_copy.get("properties"):
                input_schema_copy = {}

        filtered_tools.append(
            {
                "name": name,
                "title": title,
                "description": description,
                "inputSchema": input_schema_copy,
                "outputSchema": tool_output_schema(tool, name),
                "annotations": with_read_only_hint(name, annotations),
                "meta": meta,
                "url": f"{current_base_path(MCP_BASE_PATH)}/tools/{name}",
            }
        )

    return filtered_tools


# The MCP spec requires a tool's inputSchema to be an object schema.
EMPTY_INPUT_SCHEMA = {"type": "object"}


def map_mcp_tools(tools: Any) -> list[mcp_types.Tool]:
    """`map_tools` applied to MCP ``Tool`` models, for transports that speak MCP.

    Fields the REST shape does not carry (icons, execution) are kept as listed.
    """
    mapped_by_name = {mapped["name"]: mapped for mapped in map_tools(tools)}
    result: list[mcp_types.Tool] = []
    for tool in _to_tool_list(tools):
        mapped = mapped_by_name.get(get_tool_name(tool))
        if mapped is None:
            continue
        listed = (
            mcp_fields.dump(tool, exclude_none=True)
            if hasattr(tool, "model_dump")
            else dict(tool)
        )
        annotations = mapped["annotations"]
        if annotations is not None and hasattr(annotations, "model_dump"):
            annotations = mcp_fields.dump(annotations, exclude_none=True)
        result.append(
            mcp_types.Tool.model_validate(
                {
                    **listed,
                    "inputSchema": mapped["inputSchema"] or EMPTY_INPUT_SCHEMA,
                    "outputSchema": mapped["outputSchema"],
                    "annotations": annotations,
                }
            )
        )
    return result


def listed_output_schema(tools: Any, name: str) -> dict[str, Any] | None:
    """The outputSchema discovery lists for tool `name`, read from that one tool."""
    tool = next((t for t in _to_tool_list(tools) if get_tool_name(t) == name), None)
    return None if tool is None else tool_output_schema(tool, name)


def _read_tools_cache(
    max_age_seconds: Optional[float] = None,
) -> list[dict[str, Any]] | None:
    """Return cached tools when available, valid and not older than `max_age_seconds`."""
    if not TOOLS_CACHE_ENABLED:
        return None

    cache_file_path, _ = tools_cache_paths(TOOLS_CACHE_FILE, TOOLS_CACHE_LOCK_FILE)
    try:
        with cache_file_path.open("r") as cache_file:
            age = time.time() - os.fstat(cache_file.fileno()).st_mtime
            if max_age_seconds is not None and age > max_age_seconds:
                return None

            data = json.load(cache_file)
            if not isinstance(data, dict):
                return None

            meta = data.get("__meta__", {})
            if meta.get("version") != CACHE_VERSION:
                return None

            if meta.get("signature") != _cache_signature():
                return None

            tools = data.get("tools")
            return tools if isinstance(tools, list) else None
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(f"[ToolsCache] Unable to read cached tools: {exc}")
        return None


def _write_tools_cache(tools: list[dict[str, Any]]) -> bool:
    """
    Persist tool list to cache using a non-blocking file lock.
    If the lock is busy, skip caching and return False.
    """
    if not TOOLS_CACHE_ENABLED:
        return False

    cache_file_path, lock_file_path = tools_cache_paths(
        TOOLS_CACHE_FILE, TOOLS_CACHE_LOCK_FILE
    )
    lock_fd = None
    lock_acquired = False
    try:
        cache_file_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(lock_file_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_acquired = True
        except BlockingIOError:
            logger.debug("[ToolsCache] Cache lock busy; returning live result.")
            return False

        tmp_path = cache_file_path.with_name(cache_file_path.name + ".tmp")
        payload = {
            "__meta__": {"version": CACHE_VERSION, "signature": _cache_signature()},
            # Annotations are model objects: written as the response writes them.
            "tools": jsonable_encoder(tools),
        }
        with tmp_path.open("w") as tmp_file:
            json.dump(payload, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, cache_file_path)
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"[ToolsCache] Unable to write cached tools: {exc}")
        return False
    finally:
        if lock_fd is not None:
            try:
                if lock_acquired:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)


def store_tool_listing(tools: Any) -> None:
    """Cache a listing somebody else fetched, e.g. the startup probe."""
    if tool_listing_cacheable(None, None, None):
        mapped_tools = map_tools(_to_tool_list(tools))
        if mapped_tools:
            _write_tools_cache(mapped_tools)


async def cached_mapped_tools(
    fetch_raw_tools: Callable[[], Awaitable[Any]],
    max_age_seconds: Optional[float] = None,
) -> list[dict[str, Any]]:
    """
    Return mapped tools from cache when available, otherwise fetch and cache.
    If caching fails due to a locked file, return the live response immediately.
    """
    cached = _read_tools_cache(max_age_seconds)
    if cached is not None:
        return cached

    tools = await fetch_raw_tools()
    mapped_tools = map_tools(tools)

    if not mapped_tools:
        return mapped_tools

    if _write_tools_cache(mapped_tools):
        cached = _read_tools_cache()
        if cached is not None:
            return cached

    return mapped_tools


def inject_headers_into_args(
    tools,
    tool_name: str,
    args: Optional[Dict],
    incoming_headers: Optional[dict],
    access_token: Optional[str] = None,
) -> Dict:
    """
    Set args for tool_name from incoming_headers according to the
    MCP_MAP_HEADER_TO_INPUT mapping. Header matching is case-insensitive.
    Mapped inputs come only from headers: a value the caller sent for one is
    replaced, or dropped when the header is absent, since mapped inputs carry
    identity the caller must not choose. With forward_access_token disabled,
    a header that is a credential by name, or whose value carries the
    caller's access_token, is not mapped.
    """
    mapping = app_vars.per_server_header_map(MCP_MAP_HEADER_TO_INPUT)
    if not mapping:
        return args or {}

    # normalize incoming headers to lowercase keys for case-insensitive lookup
    headers_lc = {
        k.lower(): v for k, v in (incoming_headers.items() if incoming_headers else [])
    }

    # tools can be an object with .tools attribute or a list of tool-like dicts
    tool_list = getattr(tools, "tools", tools) if tools is not None else []
    tool_def = None
    for t in tool_list:
        name = None
        if hasattr(t, "name"):
            name = getattr(t, "name")
        elif isinstance(t, dict):
            name = t.get("name")
        if name == tool_name:
            tool_def = t
            break

    if not tool_def:
        return args or {}

    # Obtain input schema properties
    input_schema = mcp_fields.input_schema(tool_def)

    props = (
        (input_schema or {}).get("properties", {})
        if isinstance(input_schema, dict)
        else {}
    )

    out_args = dict(args or {})
    forward_credentials = current_forward_access_token(True)
    dropped_caller_inputs = []
    for input_prop, header_name in mapping.items():
        # Only consider if tool declares this property
        if input_prop not in props:
            continue
        if input_prop in out_args:
            out_args.pop(input_prop)
            dropped_caller_inputs.append(input_prop)
        header_val = headers_lc.get(header_name.lower())
        if not forward_credentials and is_caller_credential_header(
            header_name, header_val, access_token
        ):
            logger.info(
                "[HeaderMapping] Not mapping credential header %s into %s "
                "(forward_access_token is disabled)",
                header_name,
                input_prop,
            )
            continue
        if header_val is not None:
            out_args[input_prop] = header_val

    if dropped_caller_inputs:
        # Names only: the values may be identities or credentials.
        logger.warning(
            "[HeaderMapping] Ignored caller-supplied header-mapped inputs %s for %s",
            sorted(dropped_caller_inputs),
            tool_name,
        )
    return out_args


async def list_resources(list_resources: any):
    system_resources = json.loads(os.environ.get("SYSTEM_DEFINED_RESOURCES", "[]"))
    try:
        resources = await list_resources()
        resources.resources += system_resources
    except Exception as e:
        logger.warning(
            "[ResourcesHelper] Error listing resources: type=%s", type(e).__name__
        )
        # Not every MCP has list_resources, so deal with it friendly
        if is_mcp_error(e) and "Method not found" in str(e):
            if len(system_resources) < 1:
                logger.info("[ResourcesHelper] No system resources available")
                raise HTTPException(status_code=404, detail="Method not found")
            else:
                logger.info("[ResourcesHelper] Returning system resources")
                logger.debug(f"[ResourcesHelper] System resources: {system_resources}")
                resources = {"resources": system_resources}
        else:
            from app.utils.exception_logging import find_exception_in_exception_groups

            if find_exception_in_exception_groups(e, HTTPException) is not None:
                raise
            raise HTTPException(status_code=500, detail="Loading resources failed")
    return resources


async def close_idle_sessions(sessions: SessionManagerBase) -> None:
    """Stop sessions idle past MCP_SESSION_IDLE_TIMEOUT_SECONDS (0 disables)."""
    max_idle_seconds = app_vars.MCP_SESSION_IDLE_TIMEOUT_SECONDS
    if max_idle_seconds <= 0:
        return
    for session_key, mcp_task in sessions.pop_idle(max_idle_seconds):
        logger.info(
            mask_token(f"[MCP] Closing idle session: {session_key}", session_key)
        )
        try:
            await mcp_task.stop()
        except Exception:
            # The session is already out of the map; a failed stop must not fail
            # the unrelated request that triggered the sweep.
            logger.warning(
                mask_token(
                    f"[MCP] Failed to stop idle session: {session_key}", session_key
                ),
                exc_info=True,
            )


async def preflight_caller(access_token: Optional[str], *, listing: bool = False):
    """Run the bridge's caller gates (required groups, central connection policy).

    Streaming routes call this before building their response: a
    ``StreamingResponse`` starts the response before its generator enters
    :func:`mcp_session_context`, so a denial there would arrive as a 200 SSE
    error and an allowed decision too late for the attestation headers.
    """
    try:
        await ensure_caller_in_required_groups(access_token)
        await enforce_connection_policy(access_token, listing=listing)
    except CallerNotAuthorizedError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@asynccontextmanager
async def mcp_session_context(
    sessions: SessionManagerBase,
    x_inxm_mcp_session: Optional[str],
    access_token: Optional[str],
    group: Optional[str],
    incoming_headers: Optional[dict[str, str]] = None,
    listing: bool = False,
):
    """Yield a delegate with unified list_tools() and call_tool() across sessionful and sessionless modes.

    ``listing`` marks a tool-metadata read: central connection policy still
    applies (and is attested) for a verifiable caller, but an anonymous or
    unverifiable listing, such as the manager's tools crawl, is served as before.
    """
    from app.memory_scope import memory_tenant

    memory_tenant(
        incoming_headers,
        access_token,
        group,
        persistent=x_inxm_mcp_session is not None,
    )
    # Bridge-level authorization boundary: when BRIDGE_REQUIRED_GROUPS is set,
    # every request through this seam is gated before any downstream contact.
    await preflight_caller(access_token, listing=listing)

    # Sessionless path: validate group access (if present) and open a transient MCP session
    if x_inxm_mcp_session is None or current_sessionless(app_vars.MCP_SESSIONLESS):
        if group and access_token:
            data_manager = get_data_access_manager()
            try:
                data_manager.resolve_data_resource(access_token, group)
            except PermissionError as e:
                logger.warning(f"Group access denied: {str(e)}")
                raise HTTPException(status_code=403, detail=str(e))

        try:
            async with mcp_session(
                access_token=access_token,
                requested_group=group,
                incoming_headers=incoming_headers,
            ) as session:

                class SessionDelegate:
                    async def list_prompts(self):
                        return await list_prompts(session.list_prompts)

                    async def list_resources(self):
                        return await list_resources(session.list_resources)

                    async def read_resource(self, resource_name: str):
                        return enforce_response_ceiling(
                            await session.read_resource(resource_name)
                        )

                    async def list_tools(self):
                        tools = await resilient_list_tools(session)
                        return _to_tool_list(tools)

                    async def call_tool(
                        self,
                        tool_name: str,
                        args: Optional[Dict],
                        access_token_inner: Optional[str],
                    ):
                        ensure_tool_allowed(tool_name)
                        tools = await resilient_list_tools(session)
                        decorated_args = await decorate_args_with_oauth_token(
                            tools, tool_name, args, access_token_inner
                        )
                        # Inject header-mapped inputs if available
                        decorated_args = inject_headers_into_args(
                            tools,
                            tool_name,
                            decorated_args,
                            incoming_headers,
                            access_token_inner,
                        )
                        result = await session.call_tool(
                            tool_name,
                            decorated_args,
                            **downstream_call_kwargs(session.call_tool),
                        )
                        return RunToolsResult(
                            enforce_response_ceiling(result),
                            read_only=marked_read_only(tools, tool_name),
                        )

                    async def call_tool_with_progress(
                        self,
                        tool_name: str,
                        args: Optional[Dict],
                        access_token_inner: Optional[str],
                        progress_callback: Optional[Callable] = None,
                        log_callback: Optional[Callable] = None,
                    ):
                        """
                        Call a tool with progress and log callbacks for streaming updates.

                        Args:
                            tool_name: Name of the tool to call
                            args: Arguments to pass to the tool
                            access_token_inner: OAuth access token
                            progress_callback: Async callback for progress updates.
                                              Signature: (progress: float, total: float | None, message: str | None) -> None
                            log_callback: Async callback for log messages.
                                         Signature: (level: str, data: Any, logger_name: str | None) -> None
                                         Note: Log callbacks are handled via session-level notifications,
                                         so this parameter is currently informational only.

                        Returns:
                            RunToolsResult with the tool execution result
                        """
                        ensure_tool_allowed(tool_name)
                        tools = await resilient_list_tools(session)
                        decorated_args = await decorate_args_with_oauth_token(
                            tools, tool_name, args, access_token_inner
                        )
                        # Inject header-mapped inputs if available
                        decorated_args = inject_headers_into_args(
                            tools,
                            tool_name,
                            decorated_args,
                            incoming_headers,
                            access_token_inner,
                        )

                        call_fn = getattr(session, "call_tool_with_progress", None)
                        if not call_fn:
                            call_fn = getattr(session, "call_tool", None)
                        if not call_fn:
                            raise RuntimeError("MCP session missing call_tool")

                        call_kwargs: dict[str, Any] = downstream_call_kwargs(call_fn)
                        try:
                            sig = inspect.signature(call_fn)
                            if "progress_callback" in sig.parameters:
                                call_kwargs["progress_callback"] = progress_callback
                            if log_callback and "log_callback" in sig.parameters:
                                call_kwargs["log_callback"] = log_callback
                        except Exception:
                            if progress_callback:
                                call_kwargs["progress_callback"] = progress_callback
                            if log_callback:
                                call_kwargs["log_callback"] = log_callback

                        result = await call_fn(tool_name, decorated_args, **call_kwargs)
                        return RunToolsResult(enforce_response_ceiling(result))

                    async def call_tool_streaming(
                        self,
                        tool_name: str,
                        args: Optional[Dict],
                        access_token_inner: Optional[str],
                    ):
                        """
                        Stream tool execution events in normalized dict form:
                        progress/log/result.
                        """
                        event_queue: asyncio.Queue[Optional[dict[str, Any]]] = (
                            asyncio.Queue()
                        )

                        async def _progress_cb(
                            progress: float,
                            total: Optional[float] = None,
                            message: Optional[str] = None,
                        ) -> None:
                            await event_queue.put(
                                {
                                    "type": "progress",
                                    "progress": progress,
                                    "total": total,
                                    "message": message,
                                    "tool": tool_name,
                                }
                            )

                        async def _log_cb(
                            level: str,
                            data: Any,
                            logger_name: Optional[str] = None,
                        ) -> None:
                            await event_queue.put(
                                {
                                    "type": "log",
                                    "level": level,
                                    "data": data,
                                    "logger_name": logger_name,
                                    "tool": tool_name,
                                }
                            )

                        def _coerce_result_payload(result_obj: Any) -> Any:
                            structured = mcp_fields.structured_content(result_obj)
                            if structured is not None:
                                return structured
                            if hasattr(result_obj, "model_dump"):
                                try:
                                    return mcp_fields.dump(
                                        result_obj, exclude_none=True
                                    )
                                except Exception:
                                    pass
                            if isinstance(result_obj, dict):
                                return result_obj
                            return str(result_obj)

                        async def _run_tool() -> None:
                            try:
                                result_obj = await self.call_tool_with_progress(
                                    tool_name,
                                    args,
                                    access_token_inner,
                                    progress_callback=_progress_cb,
                                    log_callback=_log_cb,
                                )
                                await event_queue.put(
                                    {
                                        "type": "result",
                                        "data": _coerce_result_payload(result_obj),
                                    }
                                )
                            except Exception as exc:
                                await event_queue.put(
                                    {
                                        "type": "result",
                                        "data": {
                                            "error": f"Streaming tool execution failed: {exc}"
                                        },
                                    }
                                )
                            finally:
                                await event_queue.put(None)

                        task = asyncio.create_task(_run_tool())

                        async def _stream():
                            try:
                                while True:
                                    event = await event_queue.get()
                                    if event is None:
                                        break
                                    yield event
                            finally:
                                if not task.done():
                                    task.cancel()
                                    try:
                                        await task
                                    except asyncio.CancelledError:
                                        pass

                        return _stream()

                    async def call_prompt(
                        self,
                        prompt_name: str,
                        args: Optional[Dict],
                    ):
                        result = await call_prompt(
                            session.get_prompt, prompt_name, args
                        )
                        return enforce_response_ceiling(RunPromptResult(result))

                from app.app_facade.generated_app_tools import (
                    with_generated_ui_tools,
                )
                from app.session_manager.trace_query_tools import (
                    with_trace_query_tools,
                )

                yield with_generated_ui_tools(
                    with_trace_query_tools(SessionDelegate()),
                    access_token,
                    group,
                    incoming_headers,
                )
        except ValueError as exc:
            logger.error(f"[MCP] Failed to create session: {exc}")
            raise HTTPException(status_code=400, detail=str(exc))
        return

    # Sessionful path: reuse existing task, but surface a common delegate API
    await close_idle_sessions(sessions)
    storage_key = session_storage_key(x_inxm_mcp_session)
    mcp_task = sessions.get(storage_key)
    if isinstance(mcp_task, MCPSessionBase) and mcp_task.expired():
        sessions.pop(storage_key)
        mcp_task = None
    if not mcp_task:
        logger.warning(
            mask_token(
                f"[MCP] Session not found: {x_inxm_mcp_session}",
                x_inxm_mcp_session,
            )
        )
        raise HTTPException(
            status_code=404,
            detail="Session not found. It might have expired, please start a new.",
        )

    async def task_tools():
        try:
            return await mcp_task.request("list_tools")
        except HTTPException as error:
            if is_discovery_timeout(error) and sessions.get(storage_key) is mcp_task:
                # The task owns cancellation/transport cleanup. Remove it now
                # so a new request cannot enqueue work into that closing task.
                sessions.pop(storage_key)
            raise

    class TaskDelegate:
        async def list_tools(self):
            tools = await task_tools()
            return _to_tool_list(tools)

        async def call_tool(
            self,
            tool_name: str,
            args: Optional[Dict],
            access_token_inner: Optional[str],
        ):
            ensure_tool_allowed(tool_name)
            tools = await task_tools()
            decorated_args = await decorate_args_with_oauth_token(
                tools, tool_name, args, access_token_inner
            )
            # Inject header-mapped inputs if available
            decorated_args = inject_headers_into_args(
                tools, tool_name, decorated_args, incoming_headers, access_token_inner
            )
            result = await mcp_task.request(
                {
                    "action": "run_tool",
                    "tool_name": tool_name,
                    "args": decorated_args,
                    # Trace context is captured here because the session task
                    # runs outside this request's span context.
                    "trace_meta": build_trace_meta(),
                }
            )
            if isinstance(result, dict):
                if result.get("error") == "feedback_required":
                    raise ElicitationRequiredError(
                        result.get("elicitation") or {},
                        session_key=result.get("resume_token"),
                        requires_session=bool(result.get("requires_session")),
                    )
                if result.get("error") == "invalid_feedback":
                    raise InvalidUserFeedbackError(
                        str(result.get("detail") or "Invalid user feedback."),
                        session_key=storage_key,
                        payload=result.get("elicitation") or {},
                    )
            return RunToolsResult(
                enforce_response_ceiling(result),
                read_only=marked_read_only(tools, tool_name),
            )

        async def call_tool_with_progress(
            self,
            tool_name: str,
            args: Optional[Dict],
            access_token_inner: Optional[str],
            progress_callback: Optional[Callable] = None,
            log_callback: Optional[Callable] = None,
        ):
            """
            Call a tool with progress and log callbacks for streaming updates.

            Args:
                tool_name: Name of the tool to call
                args: Arguments to pass to the tool
                access_token_inner: OAuth access token
                progress_callback: Async callback for progress updates.
                log_callback: Async callback for log messages.

            Returns:
                RunToolsResult with the tool execution result
            """
            ensure_tool_allowed(tool_name)
            tools = await task_tools()
            decorated_args = await decorate_args_with_oauth_token(
                tools, tool_name, args, access_token_inner
            )
            decorated_args = inject_headers_into_args(
                tools, tool_name, decorated_args, incoming_headers, access_token_inner
            )
            result = await mcp_task.request(
                {
                    "action": "run_tool_with_progress",
                    "tool_name": tool_name,
                    "args": decorated_args,
                    "progress_callback": progress_callback,
                    "log_callback": log_callback,
                    "trace_meta": build_trace_meta(),
                }
            )
            if isinstance(result, dict):
                if result.get("error") == "feedback_required":
                    raise ElicitationRequiredError(
                        result.get("elicitation") or {},
                        session_key=result.get("resume_token"),
                        requires_session=bool(result.get("requires_session")),
                    )
                if result.get("error") == "invalid_feedback":
                    raise InvalidUserFeedbackError(
                        str(result.get("detail") or "Invalid user feedback."),
                        session_key=storage_key,
                        payload=result.get("elicitation") or {},
                    )
            return RunToolsResult(enforce_response_ceiling(result))

        async def call_tool_streaming(
            self,
            tool_name: str,
            args: Optional[Dict],
            access_token_inner: Optional[str],
        ):
            """
            Stream tool execution events in normalized dict form:
            progress/log/result.
            """
            event_queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()

            async def _progress_cb(
                progress: float,
                total: Optional[float] = None,
                message: Optional[str] = None,
            ) -> None:
                await event_queue.put(
                    {
                        "type": "progress",
                        "progress": progress,
                        "total": total,
                        "message": message,
                        "tool": tool_name,
                    }
                )

            async def _log_cb(
                level: str,
                data: Any,
                logger_name: Optional[str] = None,
            ) -> None:
                await event_queue.put(
                    {
                        "type": "log",
                        "level": level,
                        "data": data,
                        "logger_name": logger_name,
                        "tool": tool_name,
                    }
                )

            def _coerce_result_payload(result_obj: Any) -> Any:
                structured = mcp_fields.structured_content(result_obj)
                if structured is not None:
                    return structured
                if hasattr(result_obj, "model_dump"):
                    try:
                        return mcp_fields.dump(result_obj, exclude_none=True)
                    except Exception:
                        pass
                if isinstance(result_obj, dict):
                    return result_obj
                return str(result_obj)

            async def _run_tool() -> None:
                try:
                    result_obj = await self.call_tool_with_progress(
                        tool_name,
                        args,
                        access_token_inner,
                        progress_callback=_progress_cb,
                        log_callback=_log_cb,
                    )
                    await event_queue.put(
                        {
                            "type": "result",
                            "data": _coerce_result_payload(result_obj),
                        }
                    )
                except Exception as exc:
                    await event_queue.put(
                        {
                            "type": "result",
                            "data": {
                                "error": f"Streaming tool execution failed: {exc}"
                            },
                        }
                    )
                finally:
                    await event_queue.put(None)

            task = asyncio.create_task(_run_tool())

            async def _stream():
                try:
                    while True:
                        event = await event_queue.get()
                        if event is None:
                            break
                        yield event
                finally:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

            return _stream()

        async def list_prompts(self):
            async def request():
                return await mcp_task.request("list_prompts")

            return await list_prompts(request)

        async def list_resources(self):
            async def request():
                return await mcp_task.request("list_resources")

            return await list_resources(request)

        async def read_resource(self, resource_name: str):
            return enforce_response_ceiling(
                await mcp_task.request(
                    {"action": "read_resource", "resource_name": resource_name}
                )
            )

        async def call_prompt(
            self,
            prompt_name: str,
            args: Optional[Dict],
        ):
            async def request(prompt_name, args):
                return await mcp_task.request(
                    {"action": "get_prompt", "prompt_name": prompt_name, "args": args}
                )

            return enforce_response_ceiling(
                RunPromptResult(await call_prompt(request, prompt_name, args))
            )

    from app.app_facade.generated_app_tools import with_generated_ui_tools
    from app.session_manager.trace_query_tools import with_trace_query_tools

    try:
        yield with_generated_ui_tools(
            with_trace_query_tools(TaskDelegate()),
            access_token,
            group,
            incoming_headers,
        )
    finally:
        # No-op: persistent session remains managed elsewhere
        pass
