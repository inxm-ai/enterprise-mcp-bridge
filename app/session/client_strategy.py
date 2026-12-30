import functools
import json
import logging
import os
import threading
import uuid
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack, asynccontextmanager
from typing import AsyncIterator, Optional
from urllib.parse import urlparse

import anyio
from fastapi import HTTPException
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.client import negotiate_auto, run_input_required_driver
from mcp.client.session import ClientRequestContext
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.client.sse import sse_client
import httpx2
from mcp_types import MISSING_REQUIRED_CLIENT_CAPABILITY
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from mcp.shared._httpx_utils import (
    MCP_DEFAULT_SSE_READ_TIMEOUT,
    MCP_DEFAULT_TIMEOUT,
    create_mcp_http_client,
)
from mcp.shared.exceptions import MCPError
from mcp.shared.auth import OAuthClientMetadata, OAuthToken, OAuthClientInformationFull

from app.admission import child_slot, remote_slot, remote_identity
from app.utils import mcp_fields
from app.utils.mcp_apps import CLIENT_EXTENSIONS
from app.elicitation import (
    ElicitationError,
    ElicitationRequiredError,
    InvalidUserFeedbackError,
    UnsupportedElicitationSchemaError,
    confirmation_content,
    get_elicitation_coordinator,
)
from app.mcp_server.server_params import get_server_params
from app.multi_server import (
    current_auth_provider,
    current_command,
    current_forward_access_token,
    current_keycloak_provider_alias,
    current_remote_url,
    current_server_id,
    remote_proxy_url,
)
from app.oauth.credential_headers import is_caller_credential_header
from app.oauth.token_exchange import (
    TokenRetrieverFactory,
    TokenServiceUnavailableError,
    UserLoggedOutException,
)
from app.session.upstream_auth import add_auth_challenge_hook, watch_auth_challenges
from app.utils.exception_logging import (
    find_exception_in_exception_groups,
    log_exception_with_details,
    upstream_phase,
)
from app.vars import (
    AUTH_PROVIDER,
    KEYCLOAK_PROVIDER_ALIAS,
    MCP_REMOTE_ANON_BEARER_TOKEN,
    MCP_REMOTE_AUTH_HEADER_NAME,
    MCP_REMOTE_AUTH_HEADER_VALUE_TEMPLATE,
    MCP_REMOTE_BEARER_TOKEN,
    MCP_REMOTE_CLIENT_ID,
    MCP_REMOTE_CLIENT_SECRET,
    MCP_REMOTE_PROXY_URL,
    MCP_REMOTE_REDIRECT_URI,
    MCP_REMOTE_SCOPE,
    MCP_REMOTE_SERVER,
    MCP_REMOTE_TEARDOWN_TIMEOUT_SECONDS,
    MCP_PROTOCOL_NEGOTIATION,
)

logger = logging.getLogger("uvicorn.error")

# A random id per SSE session, the same on its GET and all its POSTs.
SESSION_AFFINITY_HEADER = "X-MCP-Session-Affinity"

# Providers that self-fetch a fresh, short-lived bearer token ambiently from
# the host platform, independent of any end-user/caller identity.
AMBIENT_IDENTITY_PROVIDERS = {"gcp-metadata", "azure-metadata", "aws-metadata"}
# Fetches its own token too, but for the caller when there is one: the remote
# gets a token meant only for it (TokenExchangeTokenRetriever). Same
# fail-closed path as the ambient providers.
TOKEN_EXCHANGE_PROVIDER = "token-exchange"
TOKEN_SERVICE_RETRY_AFTER_SECONDS = "5"


def _describe_log_data(data: object) -> str:
    """Safe metadata about an MCP log payload — never its content.

    Downstream logging notifications are arbitrary, untrusted payloads that
    can carry request arguments, results or credentials; only their shape is
    recorded — and the payload is never serialized, not even to measure it.
    """
    try:
        if isinstance(data, (dict, list)):
            return f"<payload type={type(data).__name__} items={len(data)}>"
        if isinstance(data, str):
            return f"<payload type=str chars={len(data)}>"
        return f"<payload type={type(data).__name__}>"
    except Exception:
        return f"<payload type={type(data).__name__}>"


async def _log_mcp_notification(
    params: types.LoggingMessageNotificationParams,
) -> None:
    """Record MCP server log notifications without their payload content."""
    log_fn = {
        "debug": logger.debug,
        "info": logger.info,
        "notice": logger.info,
        "warning": logger.warning,
        "error": logger.error,
        "critical": logger.critical,
        "alert": logger.critical,
        "emergency": logger.critical,
    }.get(params.level, logger.info)

    logger_name = params.logger or "MCP"
    log_fn(
        f"[MCP][{logger_name}][{params.level.upper()}] "
        f"{_describe_log_data(params.data)}"
    )


def _wrap_call_tool(session) -> None:
    """Let ``session.call_tool`` reach servers that need 2026-07-28 for a call.

    A handshake-era call refused for a missing client capability moves the
    session to the revision the server offers (capabilities then travel with
    every request) and is sent again; a server offering none keeps its error.

    From 2026-07-28 a server does not call the client back: it returns the
    questions (``input_required``), and the same call is sent again with the
    answers and its ``requestState``. The questions go to the session's own
    elicitation callback, so they are answered exactly like a server's
    elicitation request.
    """
    call_tool = session.call_tool

    @functools.wraps(call_tool)
    async def _call_tool(name, arguments=None, *args, **kwargs):
        if session.protocol_version not in MODERN_PROTOCOL_VERSIONS:
            try:
                return await call_tool(name, arguments, *args, **kwargs)
            except MCPError as refused:
                if refused.code != MISSING_REQUIRED_CLIENT_CAPABILITY:
                    raise
                await negotiate_auto(session)
                if session.protocol_version not in MODERN_PROTOCOL_VERSIONS:
                    raise
                # The refusal means the call was not executed: sending it again is safe.
                logger.info(
                    "[MCP] Protocol %s negotiated after a refused tool call",
                    session.protocol_version,
                )

        async def retry(input_responses, request_state):
            return await call_tool(
                name,
                arguments,
                *args,
                input_responses=input_responses,
                request_state=request_state,
                allow_input_required=True,
                **kwargs,
            )

        async def dispatch(key, request):
            context = ClientRequestContext(
                session=session, request_id=key, meta=request.params.meta
            )
            return await session.dispatch_input_request(context, request)

        result = await retry(None, None)
        if not isinstance(result, types.InputRequiredResult):
            return result
        try:
            return await run_input_required_driver(
                result, dispatch=dispatch, retry=retry
            )
        except Exception as exc:
            # The driver asks in a task group; callers expect the bare error.
            failure = find_exception_in_exception_groups(exc, ElicitationError)
            if failure is not None:
                raise failure
            raise

    session.call_tool = _call_tool


async def _negotiate(session) -> None:
    """Open the session at the protocol revision MCP_PROTOCOL_NEGOTIATION selects.

    ``legacy`` is the ``initialize`` handshake. ``auto`` is the SDK's own
    policy: probe ``server/discover`` (2026-07-28) and fall back to the
    handshake for a server that does not know it. The negotiated revision is
    logged once per session: the canary for which servers still speak the
    handshake era.
    """
    if MCP_PROTOCOL_NEGOTIATION == "auto":
        await negotiate_auto(session)
    else:
        await session.initialize()
    if hasattr(session, "call_tool"):
        _wrap_call_tool(session)
    server_info = getattr(session, "server_info", None)
    logger.info(
        "[MCP] Protocol %s negotiated with %s",
        getattr(session, "protocol_version", None),
        getattr(server_info, "name", None) or "unnamed server",
    )


def _proxied_client_factory(proxy: str):
    """An MCP HTTP client factory whose clients send everything through ``proxy``.

    Same defaults as the SDK's ``create_mcp_http_client``. Environment proxy
    variables are ignored: this server's traffic goes to ``proxy`` only.
    """

    def factory(headers=None, timeout=None, auth=None) -> httpx2.AsyncClient:
        return add_auth_challenge_hook(
            httpx2.AsyncClient(
                headers=headers,
                timeout=timeout
                or httpx2.Timeout(
                    MCP_DEFAULT_TIMEOUT, read=MCP_DEFAULT_SSE_READ_TIMEOUT
                ),
                auth=auth,
                proxy=proxy,
                trust_env=False,
            )
        )

    return factory


def _remote_client_factory(headers=None, timeout=None, auth=None):
    """The SDK's default MCP HTTP client, recording upstream auth refusals."""
    return add_auth_challenge_hook(
        create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    )


@asynccontextmanager
async def _streamable_client(url: str, headers=None, auth=None, proxy=None):
    """The streamable HTTP transport with the bridge's headers and auth on its client.

    SDK v2 takes a ready HTTP client instead of headers and auth; the client
    is owned here, so it is closed here. With ``proxy`` every request goes
    through that HTTP proxy.
    """
    if proxy:
        http_client = _proxied_client_factory(proxy)(headers=headers, auth=auth)
    else:
        http_client = _remote_client_factory(headers=headers, auth=auth)
    async with http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
        ):
            yield read, write


def _make_elicitation_callback(session_key: Optional[str]):
    coordinator = get_elicitation_coordinator()

    async def _elicitation_callback(_context, params: types.ElicitRequestParams):
        raw_payload = {
            "message": params.message,
            "requestedSchema": dict(
                mcp_fields.read(params, "requested_schema", "requestedSchema") or {}
            ),
            "meta": dict(params.meta or {}),
        }
        from app import vars as app_vars

        # A URL elicitation needs the person to act in a browser; never accepted here.
        # With a session the person can answer the form, so it goes to them.
        if (
            app_vars.MCP_ELICITATION_AUTO_ACCEPT
            and not session_key
            and isinstance(params, types.ElicitRequestFormParams)
        ):
            content = confirmation_content(raw_payload["requestedSchema"])
            if content is not None:
                logger.info(
                    "[Elicitation] Accepted the server's confirmation (fields: %s)",
                    sorted(content),
                )
                return types.ElicitResult(action="accept", content=content)
        try:
            response = coordinator.resolve_or_raise(
                session_key=session_key, payload=raw_payload
            )
        except (
            ElicitationRequiredError,
            InvalidUserFeedbackError,
            UnsupportedElicitationSchemaError,
        ):
            raise
        return types.ElicitResult(
            action=response.get("action") or "accept",
            content=response.get("content"),
        )

    return _elicitation_callback


class MCPClientStrategy(ABC):
    """Strategy interface for establishing MCP client sessions."""

    @asynccontextmanager
    @abstractmethod
    async def session(self) -> AsyncIterator[ClientSession]:
        """Yield an initialized MCP client session."""
        yield  # pragma: no cover


class LocalMCPClientStrategy(MCPClientStrategy):
    """Run MCP server as a local process via stdio."""

    def __init__(
        self, server_params: StdioServerParameters, *, session_key: Optional[str] = None
    ):
        self.server_params = server_params
        self.session_key = session_key

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        read_fd, write_fd = os.pipe()

        def log_output():
            with os.fdopen(read_fd, "r", errors="replace") as reader:
                for line in reader:
                    logger.info(f"[MCP Server] {line.strip()}")

        reader_thread = threading.Thread(target=log_output, daemon=True)
        reader_thread.start()

        write_file = os.fdopen(write_fd, "w")

        try:
            async with child_slot(current_server_id() or "the MCP server") as ready:
                async with stdio_client(self.server_params, errlog=write_file) as (
                    read,
                    write,
                ):
                    async with ClientSession(
                        read,
                        write,
                        logging_callback=_log_mcp_notification,
                        extensions=CLIENT_EXTENSIONS,
                        elicitation_callback=_make_elicitation_callback(
                            self.session_key
                        ),
                    ) as session:
                        await _negotiate(session)
                        ready()
                        yield session
        finally:
            try:
                write_file.close()
            except Exception:
                pass


class _EphemeralTokenStorage(TokenStorage):
    """In-memory token storage implementing the TokenStorage protocol."""

    def __init__(
        self,
        token: Optional[OAuthToken] = None,
        client_info: Optional[OAuthClientInformationFull] = None,
    ) -> None:
        self._token = token
        self._client_info = client_info

    async def get_tokens(self) -> Optional[OAuthToken]:
        return self._token

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._token = tokens

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        return self._client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._client_info = client_info


class RemoteMCPClientStrategy(MCPClientStrategy):
    """Connect to a remote MCP server over HTTP."""

    def __init__(
        self,
        url: str,
        *,
        access_token: Optional[str],
        requested_group: Optional[str],
        anon: bool,
        incoming_headers: Optional[dict[str, str]] = None,
        session_key: Optional[str] = None,
    ) -> None:
        self.url = url
        self.access_token = access_token
        self.requested_group = requested_group
        self.anon = anon
        self.session_key = session_key
        self.incoming_headers = incoming_headers or {}
        self.headers: dict[str, str] = {}
        self._auth_provider: Optional[OAuthClientProvider] = None
        self._token_storage: Optional[_EphemeralTokenStorage] = None
        self._client_metadata = self._build_client_metadata()
        # Resolved here, inside the request, for the server being connected.
        self.forward_access_token = current_forward_access_token(True)
        # Upstream traffic through an HTTP proxy, e.g. into a private
        # tailnet; None connects directly.
        from app import vars as app_vars

        # Validated again: settings_from reads it from the environment as is.
        self.proxy = (
            remote_proxy_url(
                app_vars.per_server_str("MCP_REMOTE_PROXY_URL", MCP_REMOTE_PROXY_URL)
            )
            or None
        )
        self._prepare_auth()

    def _build_client_metadata(self) -> OAuthClientMetadata:
        scope = MCP_REMOTE_SCOPE or None
        redirect_uri = MCP_REMOTE_REDIRECT_URI
        if not redirect_uri:
            parsed = urlparse(self.url)
            if parsed.scheme and parsed.netloc:
                redirect_uri = f"{parsed.scheme}://{parsed.netloc}/oauth/callback"
            else:
                redirect_uri = "https://localhost/unused-callback"
        return OAuthClientMetadata(
            redirect_uris=[redirect_uri],
            scope=scope,
        )

    def _initial_client_info(self) -> Optional[OAuthClientInformationFull]:
        if not MCP_REMOTE_CLIENT_ID:
            return None
        return OAuthClientInformationFull(
            client_id=MCP_REMOTE_CLIENT_ID,
            client_secret=MCP_REMOTE_CLIENT_SECRET or None,
            redirect_uris=self._client_metadata.redirect_uris,
            scope=self._client_metadata.scope,
        )

    def _prepare_auth(self) -> None:
        auth_provider = current_auth_provider(AUTH_PROVIDER)
        if (
            auth_provider in AMBIENT_IDENTITY_PROVIDERS
            or auth_provider == TOKEN_EXCHANGE_PROVIDER
        ):
            self._prepare_ambient_identity_auth()
            return

        if self.anon:
            logger.info(
                "[RemoteMCP] Anonymous remote session requested; skipping OAuth setup"
            )
            self._prepare_fallback_headers(anon=True)
            self._add_env_headers()
            self._forward_allowed_headers()
            return

        token_value: Optional[str] = None
        token_result: Optional[dict[str, object]] = None
        authorization_value: Optional[str] = None

        if self.access_token and not self.forward_access_token:
            logger.info(
                "[RemoteMCP] forward_access_token is disabled; the caller's "
                "token is neither exchanged nor forwarded"
            )
        elif self.access_token:
            try:
                retriever = TokenRetrieverFactory().get()
                token_result = retriever.retrieve_token(self.access_token)
                token_value = (
                    token_result.get("access_token") if token_result else None  # type: ignore[attr-defined]
                )
                if token_value:
                    logger.info(
                        "[RemoteMCP] Retrieved provider token via token exchange"
                    )
            except UserLoggedOutException:
                raise
            except TokenServiceUnavailableError:
                # The token service (e.g. INXM's OAuth broker) is down: "try
                # again", never a shared credential in the caller's place.
                raise HTTPException(
                    status_code=503,
                    detail="Sign-in for this MCP server is temporarily unavailable; retry shortly.",
                    headers={"Retry-After": TOKEN_SERVICE_RETRY_AFTER_SECONDS},
                )
            except Exception as exc:  # pragma: no cover - safety net
                log_exception_with_details(logger, "[RemoteMCP]", exc)

        if not token_value:
            # Per-user API key mode must fail closed: falling back to the
            # shared bearer token or the incoming Keycloak token would
            # silently replace the user's identity with a shared one and
            # defeat per-user isolation.
            if (
                auth_provider == "user-api-key"
                and self.access_token
                and self.forward_access_token
            ):
                raise UserLoggedOutException(
                    "Per-user API key retrieval failed; refusing to fall "
                    "back to a shared credential"
                )
            if MCP_REMOTE_BEARER_TOKEN:
                token_value = MCP_REMOTE_BEARER_TOKEN
                logger.info("[RemoteMCP] Falling back to MCP_REMOTE_BEARER_TOKEN")
            elif self.access_token and self.forward_access_token:
                # With a provider alias the remote expects the provider's
                # token; the caller's platform token must not stand in for it.
                if (
                    auth_provider == "keycloak"
                    and current_keycloak_provider_alias(KEYCLOAK_PROVIDER_ALIAS).strip()
                ):
                    raise UserLoggedOutException(
                        "Provider token exchange returned no token; refusing "
                        "to fall back to the caller's token"
                    )
                token_value = self.access_token
                logger.info("[RemoteMCP] Falling back to incoming access token")

        if token_value:
            token_type = (
                token_result.get("token_type") if token_result else "Bearer"
            ) or "Bearer"
            # Normalize token_type to proper case (Bearer, not bearer)
            if token_type.lower() == "bearer":
                token_type = "Bearer"
            authorization_value = self._format_auth_header_value(
                token_value, token_type
            )
        else:
            self._prepare_fallback_headers()

        self._add_env_headers()
        self._forward_allowed_headers()
        if authorization_value:
            self.headers[MCP_REMOTE_AUTH_HEADER_NAME] = authorization_value
            logger.info(
                "[RemoteMCP] Using provider token for %s header",
                MCP_REMOTE_AUTH_HEADER_NAME,
            )

    def _prepare_ambient_identity_auth(self) -> None:
        """Auth for providers that self-fetch a token from the host platform.

        Cloud-agnostic on purpose: which platform it is lives entirely in
        the TokenRetriever subclass the factory returns. No fallback to
        MCP_REMOTE_BEARER_TOKEN or the incoming access token — a retriever
        failure here is fail-closed and propagates as UserLoggedOutException.
        Also serves token-exchange, whose retriever uses the caller's token
        when there is one; an unreachable token endpoint is a 503 there.
        """
        retriever = TokenRetrieverFactory().get()
        caller_token = (self.access_token or "") if self.forward_access_token else ""
        try:
            token_result = retriever.retrieve_token(caller_token)
        except TokenServiceUnavailableError:
            # The token endpoint is down or failing: "try again", not
            # "not allowed".
            raise HTTPException(
                status_code=503,
                detail="Sign-in for this MCP server is temporarily unavailable; retry shortly.",
                headers={"Retry-After": TOKEN_SERVICE_RETRY_AFTER_SECONDS},
            )
        token_value = token_result.get("access_token") if token_result else None
        if not token_value:
            raise UserLoggedOutException(
                "Ambient identity provider returned no usable token"
            )
        token_type = (
            token_result.get("token_type") if token_result else "Bearer"
        ) or "Bearer"
        if token_type.lower() == "bearer":
            token_type = "Bearer"
        authorization_value = self._format_auth_header_value(token_value, token_type)

        self._add_env_headers()
        self._forward_allowed_headers()
        self.headers[MCP_REMOTE_AUTH_HEADER_NAME] = authorization_value
        logger.info(
            "[RemoteMCP] Using ambient identity token for %s header",
            MCP_REMOTE_AUTH_HEADER_NAME,
        )

    @staticmethod
    def _format_auth_header_value(token_value: str, token_type: str = "Bearer") -> str:
        if MCP_REMOTE_AUTH_HEADER_VALUE_TEMPLATE:
            return MCP_REMOTE_AUTH_HEADER_VALUE_TEMPLATE.format(
                token=token_value, token_type=token_type
            )
        return f"{token_type} {token_value}"

    def _add_env_headers(self) -> None:
        for key, value in os.environ.items():
            if key.startswith("MCP_REMOTE_HEADER_"):
                header_name = key[len("MCP_REMOTE_HEADER_") :].replace("_", "-")
                if header_name and value:
                    self.headers[header_name] = value
                    logger.info(
                        f"[RemoteMCP] Adding custom header from environment: {header_name}"
                    )

    def _may_forward_header(self, name: str, value: str) -> bool:
        if self.forward_access_token:
            return True
        if is_caller_credential_header(name, value, self.access_token):
            logger.info(
                "[RemoteMCP] Not forwarding credential header %s "
                "(forward_access_token is disabled)",
                name,
            )
            return False
        return True

    def _forward_allowed_headers(self) -> None:
        """Forward allowed incoming headers to the remote MCP server."""
        from app import vars as app_vars

        forward_headers = app_vars.per_server_list(
            "MCP_REMOTE_SERVER_FORWARD_HEADERS",
            app_vars.MCP_REMOTE_SERVER_FORWARD_HEADERS,
        )
        if not forward_headers:
            return

        if any(h == "*" for h in forward_headers):
            ignored = {
                "content-length",
                "connection",
                "host",
                "keep-alive",
                "proxy-authenticate",
                "proxy-authorization",
                "te",
                "trailer",
                "transfer-encoding",
                "upgrade",
            }
            for key, value in self.incoming_headers.items():
                if not value:
                    continue
                if key.lower() in ignored:
                    continue
                if not self._may_forward_header(key, value):
                    continue
                self.headers[key] = value
                logger.info(f"[RemoteMCP] Forwarding incoming header: {key}")
            return

        for header_name in forward_headers:
            # Case-insensitive header lookup
            for key, value in self.incoming_headers.items():
                if key.lower() == header_name.lower() and value:
                    if not self._may_forward_header(key, value):
                        break
                    self.headers[header_name] = value
                    logger.info(
                        f"[RemoteMCP] Forwarding incoming header: {header_name}"
                    )
                    break

    def _prepare_fallback_headers(self, *, anon: bool = False) -> None:
        header_name = MCP_REMOTE_AUTH_HEADER_NAME
        from app import vars as app_vars

        anon_token = app_vars.per_server_str(
            "MCP_REMOTE_ANON_BEARER_TOKEN", MCP_REMOTE_ANON_BEARER_TOKEN
        )
        if anon and anon_token and header_name not in self.headers:
            self.headers[header_name] = self._format_auth_header_value(anon_token)
            logger.info(
                f"[RemoteMCP] Using MCP_REMOTE_ANON_BEARER_TOKEN for {header_name} header"
            )
            return

        if MCP_REMOTE_BEARER_TOKEN and header_name not in self.headers:
            self.headers[header_name] = self._format_auth_header_value(
                MCP_REMOTE_BEARER_TOKEN
            )
            logger.info(
                f"[RemoteMCP] Using MCP_REMOTE_BEARER_TOKEN for {header_name} header"
            )
        elif (
            self.access_token
            and self.forward_access_token
            and header_name not in self.headers
        ):
            self.headers[header_name] = self._format_auth_header_value(
                self.access_token
            )
            logger.info(
                f"[RemoteMCP] Using incoming access token for {header_name} header"
            )

    @staticmethod
    async def _redirect_handler(url: str) -> None:  # pragma: no cover - defensive
        logger.error(
            "[RemoteMCP] OAuth redirect requested (%s) but interactive flows are unsupported",
            url,
        )
        raise RuntimeError("Interactive OAuth redirect unsupported in server mode")

    @staticmethod
    async def _callback_handler() -> (
        tuple[str, Optional[str]]
    ):  # pragma: no cover - defensive
        raise RuntimeError("Interactive OAuth callback unsupported in server mode")

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        async with remote_slot(self.url):
            async with self._remote_session() as session:
                yield session

    @asynccontextmanager
    async def _remote_session(self) -> AsyncIterator[ClientSession]:
        headers = self.headers or None
        logger.info("[RemoteMCP] Creating session server=%s", remote_identity(self.url))
        logger.info(
            f"[RemoteMCP] Headers keys: {list(headers.keys()) if headers else 'None'}"
        )
        if headers and "Authorization" in headers:
            logger.info("[RemoteMCP] Authorization header present")

        # Detect if this is an SSE-only endpoint (like Atlassian)
        # SSE endpoints typically end with /sse or only support GET+SSE
        use_sse_only = self.url.endswith("/sse")
        stack = AsyncExitStack()
        try:
            with upstream_phase("transport"):
                if use_sse_only:
                    logger.info(
                        "[RemoteMCP] Using SSE-only client (detected /sse endpoint)"
                    )
                    # An SSE session lives in one pod of the server: a load
                    # balancer can hash this to keep its requests together.
                    read, write = await stack.enter_async_context(
                        sse_client(
                            self.url,
                            headers={
                                **(headers or {}),
                                SESSION_AFFINITY_HEADER: uuid.uuid4().hex,
                            },
                            httpx_client_factory=(
                                _proxied_client_factory(self.proxy)
                                if self.proxy
                                else _remote_client_factory
                            ),
                        )
                    )
                else:
                    logger.info(
                        "[RemoteMCP] Using StreamableHTTP client (full protocol)"
                    )
                    read, write = await stack.enter_async_context(
                        _streamable_client(
                            self.url,
                            headers=headers,
                            auth=self._auth_provider,
                            **({"proxy": self.proxy} if self.proxy else {}),
                        )
                    )

            session = await stack.enter_async_context(
                ClientSession(
                    read,
                    write,
                    logging_callback=_log_mcp_notification,
                    extensions=CLIENT_EXTENSIONS,
                    elicitation_callback=_make_elicitation_callback(self.session_key),
                )
            )
            # The SDK reports an upstream 401/403 as a bare -32603; recover
            # it as a typed "sign in to this service" error.
            watch_auth_challenges(session, unanswered_on_refusal=use_sse_only)
            with upstream_phase("initialization"):
                await _negotiate(session)
            with upstream_phase("execution"):
                yield session
        finally:
            # Close under an anyio shield, never asyncio.shield: the transports
            # are anyio task groups, and an uncancellable asyncio future inside
            # a cancelled anyio scope makes _deliver_cancellation respin every
            # event-loop tick, pinning the CPU for the life of the process.
            # The timeout guarantees the scope exits even if teardown hangs.
            try:
                with anyio.move_on_after(
                    MCP_REMOTE_TEARDOWN_TIMEOUT_SECONDS, shield=True
                ) as teardown_scope:
                    await stack.aclose()
                if teardown_scope.cancelled_caught:
                    logger.warning(
                        "[RemoteMCP] Transport teardown timed out after "
                        f"{MCP_REMOTE_TEARDOWN_TIMEOUT_SECONDS}s; abandoning close"
                    )
            except Exception as exc:
                logger.debug(
                    "[RemoteMCP] Error while closing transport: type=%s",
                    type(exc).__name__,
                )


def build_mcp_client_strategy(
    *,
    access_token: Optional[str],
    requested_group: Optional[str],
    anon: bool = False,
    incoming_headers: Optional[dict[str, str]] = None,
    session_key: Optional[str] = None,
) -> MCPClientStrategy:
    from app.memory_scope import memory_tenant

    tenant = memory_tenant(
        incoming_headers,
        access_token,
        requested_group,
        persistent=session_key is not None,
    )
    remote_server = current_remote_url(MCP_REMOTE_SERVER).strip()
    if remote_server:
        if tenant is not None:
            from fastapi import HTTPException

            raise HTTPException(400, "Scoped memory requires a local memory child")
        mcp_command = current_command(os.environ.get("MCP_SERVER_COMMAND", "")).strip()
        if mcp_command:
            logger.error(
                "[ClientStrategy] MCP_REMOTE_SERVER and MCP_SERVER_COMMAND are both set; cannot use both"
            )
            raise ValueError(
                "MCP_REMOTE_SERVER cannot be used together with MCP_SERVER_COMMAND"
            )
        logger.info(
            "Using remote MCP server identity=%s", remote_identity(remote_server)
        )
        return RemoteMCPClientStrategy(
            remote_server,
            access_token=access_token,
            requested_group=requested_group,
            anon=anon,
            incoming_headers=incoming_headers,
            session_key=session_key,
        )

    params = dict(access_token=access_token, requested_group=requested_group, anon=anon)
    if tenant is not None:
        params["memory_tenant"] = tenant
    server_params = get_server_params(**params)
    return LocalMCPClientStrategy(server_params, session_key=session_key)
