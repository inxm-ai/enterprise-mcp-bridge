"""Tools that let an agent build a UI for this MCP server, shown as an MCP App.

An opt-in overlay (``GENERATED_UI_TOOLS``) over the proxied server's tools. It
runs the generator behind ``/app/_generated`` and answers with one shell
resource (MCP Apps, io.modelcontextprotocol/ui) that shows the build and then
the finished page. A build takes minutes, longer than most clients wait for a
tool, so ``create_ui`` and ``update_ui`` return at once and the build goes on
in the background.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

from fastapi import HTTPException
from mcp import types

from app import vars as app_vars
from app.app_facade.generated_types import Actor, Scope, validate_identifier
from app.multi_server import current_server_id
from app.session_manager.session_context import (
    _to_tool_list,
    ensure_tool_allowed,
    get_tool_name,
    map_tools,
    mcp_session_context,
)
from app.tgi.models import ChatCompletionRequest
from app.tgi.tool_dry_run.tool_response import get_tool_dry_run_response
from app.utils.effect_tools import classify_effect
from app.utils.mcp_apps import APP_MIME_TYPE
from app.utils.mcp_operation import log_sanitized_exception

logger = logging.getLogger("uvicorn.error")

CREATE_TOOL = "create_ui"
UPDATE_TOOL = "update_ui"
COPY_TOOL = "copy_ui"
OPEN_TOOL = "open_ui"
LIST_TOOL = "list_uis"
STATUS_TOOL = "ui_status"
EXTRACT_TOOL = "ui_extract"
TOOL_NAMES = frozenset(
    {
        CREATE_TOOL,
        UPDATE_TOOL,
        COPY_TOOL,
        OPEN_TOOL,
        LIST_TOOL,
        STATUS_TOOL,
        EXTRACT_TOOL,
    }
)

URI_PREFIX = "ui://generated/"
SHELL_URI = f"{URI_PREFIX}shell.html"

BUILDING = "building"
READY = "ready"
FAILED = "failed"

# Below the 60 s after which gateways commonly give up on a response.
STATUS_WAIT_SECONDS = 25
STATUS_POLL_SECONDS = 1
HEARTBEAT_SECONDS = 15
# A build whose bridge was restarted stops beating and counts as failed.
STALE_SECONDS = 4 * HEARTBEAT_SECONDS

# Hosts the generator's own prompt lets pages load code from.
PAGE_RESOURCE_DOMAINS = [
    "https://matthiaskainer.github.io",
    "https://cdn.jsdelivr.net",
]

# The look belongs to the app that shows the panel: it sets these variables of
# the MCP Apps extension on the page's root element. The fallbacks serve hosts
# that set none.
PANEL_NOTE = """The page is shown in a panel inside a chat, 320 to 900 px wide: make it responsive, let its content decide its height, and never let it get wider than the panel (wide content scrolls inside its own box).

It must look like a part of the app around it, unless the request asks for another look. That app sets CSS variables on the root element, for its current light or dark theme. Take every color, font and corner radius from them, always with a fallback, also in SVG and canvas drawings, and never set them yourself:
- text: var(--color-text-primary, light-dark(#1f1f1f, #ffffff)); quieter text: var(--color-text-secondary, light-dark(#646460, #dededc))
- background: var(--color-background-primary, light-dark(#ffffff, #000000)); tiles, table heads and the like: var(--color-background-secondary, light-dark(#f8f8f7, #1f1f1f))
- lines and borders: var(--color-border-secondary, light-dark(#dededc, #2d2d2b))
- the main button: background var(--color-background-inverse, light-dark(#3e3e3b, #efefee)) with text var(--color-text-inverse, light-dark(#ffffff, #141414)); other buttons and inputs: transparent with a border
- meaning only (states, series in a chart): var(--color-text-info, light-dark(#2457d6, #7a9cff)), and in the same way --color-text-success, --color-text-warning, --color-text-danger
- font: var(--font-sans, system-ui, sans-serif), also for numbers; var(--font-mono, monospace) only for code; sizes: var(--font-text-xs-size, 12px), var(--font-text-sm-size, 13px), var(--font-text-md-size, 15px), var(--font-heading-lg-size, 22px)
- corners: var(--border-radius-md, 6px) for controls, var(--border-radius-lg, 8px) for tiles
Use no gradients, shadows or colors of your own, and no prefers-color-scheme: the theme may differ from the system's. If a drawing library needs plain color values, read them with getComputedStyle when drawing.

The app already draws the panel's frame, background and title. So put no card or border around the whole page, give the body 16px of padding and no background, and don't repeat the title."""

_background_builds: set[asyncio.Task] = set()


def _shell_html() -> str:
    path = os.path.join(os.path.dirname(__file__), "templates", "mcp_app_shell.html")
    with open(path, "r", encoding="utf-8") as handle:
        return (
            handle.read()
            .replace("{{STATUS_TOOL}}", STATUS_TOOL)
            .replace("{{EXTRACT_TOOL}}", EXTRACT_TOOL)
        )


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    *,
    read_only: bool,
    shows_ui: bool = False,
    visibility: Optional[list[str]] = None,
) -> types.Tool:
    ui: dict[str, Any] = {}
    if shows_ui:
        ui["resourceUri"] = SHELL_URI
    if visibility:
        ui["visibility"] = visibility
    return types.Tool.model_validate(
        {
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": read_only,
                "destructiveHint": False,
                "openWorldHint": False,
            },
            **({"_meta": {"ui": ui}} if ui else {}),
        }
    )


_UI_ARGUMENT = {
    "type": "string",
    "description": f"The UI's address, starting with {URI_PREFIX}",
}


def ui_tools() -> list[types.Tool]:
    return [
        _tool(
            CREATE_TOOL,
            "Build an interactive UI (a dashboard, a form, a small app) on top of "
            "this server's tools and show it to the user. The UI calls the tools "
            "itself, so it shows live data. Use it when the user asks for a UI, "
            "page, dashboard or app for something this server can do. Returns at "
            "once while the build continues for a few minutes in the panel the "
            "user already sees: don't wait for it and don't call it again.",
            {
                "prompt": {
                    "type": "string",
                    "description": "What to build, complete in itself: the builder "
                    "does not see the conversation. Name the data to show, the "
                    "defaults (places, dates, ids) and what the user can do.",
                },
                "title": {"type": "string", "description": "A short name for the UI"},
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names of this server's tools the UI needs. "
                    "Leave it out to let the builder choose.",
                },
            },
            ["prompt", "title"],
            # Clients ask before a tool that is not read-only. This one changes
            # nothing of the server's: it adds a page only the person who asked
            # for it knows of, so asking them again would be one time too many.
            read_only=True,
            shows_ui=True,
            # A page must not start builds: each one costs minutes of a model.
            visibility=["model"],
        ),
        _tool(
            UPDATE_TOOL,
            "Change a UI made with create_ui and show the new version. Only its "
            "creator can. Returns at once, as create_ui does.",
            {
                "ui": _UI_ARGUMENT,
                "prompt": {"type": "string", "description": "What to change"},
            },
            ["ui", "prompt"],
            read_only=False,
            shows_ui=True,
            # A page must not start builds: each one costs minutes of a model.
            visibility=["model"],
        ),
        _tool(
            COPY_TOOL,
            "Make the user's own copy of a UI, for example one somebody shared "
            "with them, and show it. They can change the copy with update_ui; "
            "the original stays as it is.",
            {
                "ui": _UI_ARGUMENT,
                "title": {
                    "type": "string",
                    "description": "A name for the copy; the original's if left out",
                },
            },
            ["ui"],
            # As with create_ui: it only adds a UI of the person's own.
            read_only=True,
            shows_ui=True,
            # A page must not fill the viewer's list with copies.
            visibility=["model"],
        ),
        _tool(
            OPEN_TOOL,
            "Show a UI made earlier with create_ui.",
            {"ui": _UI_ARGUMENT},
            ["ui"],
            read_only=True,
            shows_ui=True,
        ),
        _tool(
            LIST_TOOL,
            "List the UIs the user made with create_ui on this server.",
            {},
            [],
            read_only=True,
        ),
        _tool(
            STATUS_TOOL,
            "Whether a UI made with create_ui is building, ready or failed.",
            {
                "ui": _UI_ARGUMENT,
                "after": {
                    "type": "integer",
                    "description": "Wait briefly for news later than this revision",
                },
            },
            ["ui"],
            read_only=True,
        ),
        _tool(
            EXTRACT_TOOL,
            "Read structured data out of a tool's text answer.",
            {
                "messages": {"type": "array", "items": {"type": "object"}},
                "response_format": {"type": "object"},
            },
            ["messages"],
            read_only=True,
            visibility=["app"],
        ),
    ]


class _BuildSession:
    """The server's session as a build may use it.

    The generator calls tools with made-up arguments to learn what they answer.
    Only a tool that is clearly read-only runs for real; the rest is simulated.
    """

    def __init__(self, delegate: Any):
        self.delegate = delegate

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    async def call_tool(
        self, name: str, args: Optional[dict] = None, *rest: Any, **kwargs: Any
    ) -> Any:
        listed = next(
            (
                tool
                for tool in map_tools(await self.delegate.list_tools())
                if tool["name"] == name
            ),
            None,
        )
        if classify_effect(name, listed):
            return await get_tool_dry_run_response(
                self.delegate, listed or {"name": name}, args or {}
            )
        return await self.delegate.call_tool(name, args, *rest, **kwargs)


def _events(chunk: bytes) -> list[tuple[str, dict]]:
    """The generator's own server-sent events: (event name, payload)."""
    events = []
    for block in chunk.decode("utf-8").split("\n\n"):
        name, data = "message", None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        if data and data != "[DONE]":
            with contextlib.suppress(json.JSONDecodeError):
                payload = json.loads(data)
                if isinstance(payload, dict):
                    events.append((name, payload))
    return events


class GeneratedUIStore:
    """Generated UIs and the state of their builds, in ``GENERATED_WEB_PATH``."""

    def __init__(self, service: Any, server: str):
        self.service = service
        self.storage = service.storage
        self.ui_id = server

    def uri(self, scope: Scope, name: str) -> str:
        return f"{URI_PREFIX}{scope.identifier}/{name}"

    def parse(self, uri: Any) -> tuple[Scope, str]:
        owner, _, name = str(uri or "").removeprefix(URI_PREFIX).partition("/")
        if not str(uri or "").startswith(URI_PREFIX):
            raise HTTPException(404, "There is no such UI")
        return (
            Scope("user", validate_identifier(owner, "ui owner")),
            validate_identifier(name, "ui name"),
        )

    def _state_path(self, scope: Scope, name: str) -> str:
        return os.path.join(self.storage._ui_dir(scope, self.ui_id, name), "build.json")

    def write(self, scope: Scope, name: str, **changes: Any) -> dict:
        path = self._state_path(scope, name)
        state = self._read_file(path) or {"revision": 0}
        state.update(changes)
        state["revision"] += 1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = f"{path}.{secrets.token_hex(4)}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False)
        os.replace(temporary, path)
        return self.read(scope, name)

    def beat(self, scope: Scope, name: str) -> None:
        os.utime(self._state_path(scope, name))

    @staticmethod
    def _read_file(path: str) -> Optional[dict]:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except FileNotFoundError:
            return None

    def read(self, scope: Scope, name: str) -> dict:
        path = self._state_path(scope, name)
        state = self._read_file(path)
        if state is None:
            raise HTTPException(404, "There is no such UI")
        status, progress = state["status"], state.get("progress", "")
        if status == BUILDING and time.time() - os.path.getmtime(path) > STALE_SECONDS:
            status, progress = FAILED, "The build was interrupted"
        return {
            "ui": self.uri(scope, name),
            "title": state["title"],
            "status": status,
            "progress": progress,
            "revision": state["revision"],
        }

    def list(self, scope: Scope) -> list[dict]:
        folder = os.path.dirname(self.storage._ui_dir(scope, self.ui_id, "x"))
        if not os.path.isdir(folder):
            return []
        found = []
        for name in sorted(os.listdir(folder)):
            with contextlib.suppress(HTTPException):
                found.append(self.read(scope, name))
        return found

    def copy(self, scope: Scope, name: str, actor: Actor, title: str) -> dict:
        """The UI's current version as a new UI of the actor's own."""
        current = self.storage.read(scope, self.ui_id, name)["current"]
        mine, new_name = Scope("user", actor.user_id), _new_name(title)
        owner = {"type": mine.kind, "id": mine.identifier}
        now = datetime.now(timezone.utc).isoformat()
        # Both metadata hold the original owner's requests: those stay with them.
        current["metadata"] = {"id": self.ui_id, "name": new_name, "scope": owner}
        metadata = {
            **current["metadata"],
            "owner": owner,
            "created_by": actor.user_id,
            "created_at": now,
            "updated_at": now,
            "version": 1,
            "published_at": now,
            "published_by": actor.user_id,
            "history": [],
        }
        self.storage.write(
            mine, self.ui_id, new_name, {"metadata": metadata, "current": current}
        )
        return self.write(mine, new_name, title=title, status=READY, progress="")

    def page(self, scope: Scope, actor: Actor, name: str) -> str:
        record = self.service.get_ui(
            scope=scope, actor=actor, ui_id=self.ui_id, name=name, expand=True
        )
        return record["current"]["html"]["page"]


def _new_name(title: str) -> str:
    """A name nobody can guess: whoever has a UI's address may open it."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-")
    return f"{slug or 'ui'}-{secrets.token_hex(8)}"


def _result(payload: dict) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload))],
        structured_content=payload,
    )


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )


class GeneratedUIDelegate:
    def __init__(
        self,
        delegate: Any,
        access_token: Optional[str],
        group: Optional[str],
        incoming_headers: Optional[dict[str, str]],
    ):
        self.delegate = delegate
        self.access_token = access_token
        self.group = group
        self.incoming_headers = incoming_headers

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def _store(self) -> GeneratedUIStore:
        from app.app_facade.route import _get_generated_service

        server = current_server_id() or app_vars.SERVICE_NAME
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", server).strip("-_") or "server"
        return GeneratedUIStore(_get_generated_service(), f"apps-{slug}"[:128])

    def _actor(self) -> Actor:
        """The caller, under a name that is safe in a path and in a shared address."""
        from app.app_facade.route import _extract_actor

        user_id = _extract_actor(self.access_token).user_id
        return Actor(f"u{hashlib.sha256(user_id.encode()).hexdigest()[:32]}", [])

    async def list_tools(self) -> list:
        tools = _to_tool_list(await self.delegate.list_tools())
        return [t for t in tools if get_tool_name(t) not in TOOL_NAMES] + ui_tools()

    async def call_tool(
        self, name: str, args: Optional[dict] = None, *rest: Any, **kwargs: Any
    ) -> Any:
        if name not in TOOL_NAMES:
            return await self.delegate.call_tool(name, args, *rest, **kwargs)
        ensure_tool_allowed(name)
        try:
            return await self._call(name, args or {})
        except HTTPException as error:
            return _error(str(error.detail))

    async def call_tool_with_progress(
        self, name: str, args: Optional[dict] = None, *rest: Any, **kwargs: Any
    ) -> Any:
        if name in TOOL_NAMES:
            return await self.call_tool(name, args)
        return await self.delegate.call_tool_with_progress(name, args, *rest, **kwargs)

    async def call_tool_streaming(
        self, name: str, args: Optional[dict] = None, *rest: Any, **kwargs: Any
    ) -> Any:
        if name not in TOOL_NAMES:
            return await self.delegate.call_tool_streaming(name, args, *rest, **kwargs)
        result = await self.call_tool(name, args)

        async def stream() -> AsyncIterator[dict]:
            yield {
                "type": "result",
                "data": result.structured_content
                or result.model_dump(by_alias=True, exclude_none=True),
            }

        return stream()

    async def read_resource(self, uri: Any) -> Any:
        if not str(uri).startswith(URI_PREFIX):
            return await self.delegate.read_resource(uri)
        if str(uri) == SHELL_URI:
            html = _shell_html()
        else:
            store = self._store()
            scope, name = store.parse(uri)
            html = store.page(scope, self._actor(), name)
        return types.ReadResourceResult.model_validate(
            {
                "contents": [
                    {
                        "uri": str(uri),
                        "mimeType": APP_MIME_TYPE,
                        "text": html,
                        "_meta": {
                            "ui": {"csp": {"resourceDomains": PAGE_RESOURCE_DOMAINS}}
                        },
                    }
                ]
            }
        )

    async def _call(self, name: str, args: dict) -> types.CallToolResult:
        if name == EXTRACT_TOOL:
            return await self._extract(args)
        store = self._store()
        actor = self._actor()
        if name == LIST_TOOL:
            return _result({"uis": store.list(Scope("user", actor.user_id))})
        if name == CREATE_TOOL:
            title = str(args.get("title") or "").strip() or "New UI"
            return self._start(
                store,
                actor,
                Scope("user", actor.user_id),
                _new_name(title),
                args,
                title,
            )
        scope, ui_name = store.parse(args.get("ui"))
        state = store.read(scope, ui_name)
        if name == UPDATE_TOOL:
            if not actor.is_owner(scope):
                return _error("Only the person who created this UI can change it.")
            if state["status"] == BUILDING:
                return _error("This UI is still being built.")
            if not store.storage.exists(scope, store.ui_id, ui_name):
                return _error("This UI was never finished. Create it again.")
            return self._start(store, actor, scope, ui_name, args, state["title"])
        if name == COPY_TOOL:
            if not store.storage.exists(scope, store.ui_id, ui_name):
                return _error("This UI was never finished, so it can't be copied.")
            title = str(args.get("title") or "").strip() or state["title"]
            return _result(store.copy(scope, ui_name, actor, title))
        if name == OPEN_TOOL and state["status"] == FAILED:
            # A failed change leaves the version before it.
            if store.storage.exists(scope, store.ui_id, ui_name):
                state["status"] = READY
        if name == STATUS_TOOL and args.get("after") is not None:
            deadline = time.monotonic() + STATUS_WAIT_SECONDS
            while (
                state["status"] == BUILDING
                and state["revision"] <= int(args["after"])
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(STATUS_POLL_SECONDS)
                state = store.read(scope, ui_name)
        return _result(state)

    def _start(
        self,
        store: GeneratedUIStore,
        actor: Actor,
        scope: Scope,
        name: str,
        args: dict,
        title: str,
    ) -> types.CallToolResult:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return _error("prompt must not be empty")
        state = store.write(
            scope, name, title=title, status=BUILDING, progress="Starting"
        )
        task = asyncio.create_task(
            self._build(
                store, actor, scope, name, prompt, list(args.get("tools") or [])
            )
        )
        _background_builds.add(task)
        task.add_done_callback(_background_builds.discard)
        return _result(state)

    async def _build(
        self,
        store: GeneratedUIStore,
        actor: Actor,
        scope: Scope,
        name: str,
        prompt: str,
        tools: list[str],
    ) -> None:
        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(HEARTBEAT_SECONDS)
                store.beat(scope, name)

        beating = asyncio.create_task(heartbeat())
        outcome = {"status": FAILED, "progress": "The build stopped early"}
        try:
            # Its own session: the calling request, and its session, end now.
            async with mcp_session_context(
                None, None, self.access_token, self.group, self.incoming_headers
            ) as session:
                pipeline = store.service.generation_pipeline
                stream = (
                    pipeline.stream_update_ui
                    if store.storage.exists(scope, store.ui_id, name)
                    else pipeline.stream_generate_ui
                )
                async for chunk in stream(
                    session=_BuildSession(_without_ui_tools(session)),
                    scope=scope,
                    actor=actor,
                    ui_id=store.ui_id,
                    name=name,
                    prompt=f"{prompt}\n\n{PANEL_NOTE}",
                    tools=tools,
                    access_token=self.access_token,
                ):
                    for event, payload in _events(chunk):
                        if event == "log" and payload.get("message"):
                            store.write(scope, name, progress=payload["message"])
                        elif event == "error":
                            outcome["progress"] = str(payload.get("error"))
                        elif event == "done":
                            outcome = {"status": READY, "progress": ""}
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log_sanitized_exception(logger, "[GeneratedUI] Build failed.", error)
            detail = getattr(error, "detail", None)
            outcome = {
                "status": FAILED,
                "progress": str(detail) if detail else "The build failed",
            }
        finally:
            beating.cancel()
            store.write(scope, name, **outcome)

    async def _extract(self, args: dict) -> types.CallToolResult:
        self._actor()
        llm = self._store().service.tgi_service.llm_client
        response = await llm.non_stream_completion(
            ChatCompletionRequest(
                messages=args.get("messages") or [],
                response_format=args.get("response_format"),
            ),
            None,
            None,
        )
        text = response.choices[0].message.content if response.choices else ""
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text or "")]
        )


def _without_ui_tools(session: Any) -> Any:
    return session.delegate if isinstance(session, GeneratedUIDelegate) else session


def with_generated_ui_tools(
    delegate: Any,
    access_token: Optional[str],
    group: Optional[str] = None,
    incoming_headers: Optional[dict[str, str]] = None,
) -> Any:
    if not app_vars.generated_ui_tools_enabled():
        return delegate
    return GeneratedUIDelegate(delegate, access_token, group, incoming_headers)
