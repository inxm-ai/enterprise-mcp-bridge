import os
import json
import re
from fnmatch import fnmatchcase
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.multi_server import (
    current_setting,
    current_tool_input_schemas,
    current_tool_output_schemas,
    remote_proxy_url,
    trace_query_url,
)
from app.utils.effect_tools import is_effect_tool

SERVICE_NAME = os.getenv("SERVICE_NAME", "enterprise-mcp-bridge")
TOKEN_NAME = os.environ.get("TOKEN_NAME", "X-Auth-Request-Access-Token")
TOKEN_COOKIE_NAME = os.environ.get("TOKEN_COOKIE_NAME", "_oauth2_proxy")
TOKEN_SOURCE = os.environ.get("TOKEN_SOURCE", "header").lower()
SESSION_FIELD_NAME = os.environ.get("SESSION_FIELD_NAME", "x-inxm-mcp-session")
DRY_RUN_HEADER_NAME = "X-Inxm-Dry-Run"
# In a dry run, asks that this call be simulated even though it only reads:
# its arguments come from a simulated call's answer (a made-up id), so the
# real service could only answer "not found".
DRY_RUN_SIMULATE_HEADER_NAME = "X-Inxm-Dry-Run-Simulate"
# Marks a simulated answer, on the response and in the result's `_meta`.
SIMULATED_HEADER_NAME = "X-Inxm-Simulated"
SIMULATED_META_KEY = "inxm/simulated"
MCP_BASE_PATH = os.environ.get("MCP_BASE_PATH", "")
INCLUDE_TOOLS = [t for t in os.environ.get("INCLUDE_TOOLS", "").split(",") if t]
EXCLUDE_TOOLS = [t for t in os.environ.get("EXCLUDE_TOOLS", "").split(",") if t]
# Tools that are modifying or notifying or similar. The entry "auto" enables
# automatic classification (see app.utils.effect_tools). In multi-server mode a
# server's "effect_tools" overrides this; read it via current_effect_tools().
EFFECT_TOOLS = [
    pattern.strip()
    for pattern in os.environ.get("EFFECT_TOOLS", "").split(",")
    if pattern.strip()
]

# Tools to advertise as read-only (MCP `readOnlyHint`), as glob patterns, for
# upstream servers that do not annotate their reads. Clients use the hint to
# run a call without asking for approval, so list only tools that change nothing.
READ_ONLY_TOOLS = [
    pattern.strip()
    for pattern in os.environ.get("READ_ONLY_TOOLS", "").split(",")
    if pattern.strip()
]


def tool_matches_patterns(tool_name: str, patterns: list[str]) -> bool:
    """Return whether a tool name matches one of the configured glob patterns."""
    if not isinstance(tool_name, str) or not tool_name:
        return False
    return any(fnmatchcase(tool_name, pattern) for pattern in patterns)


def is_dry_run_requested(dry_run_header: Optional[str]) -> bool:
    return bool(dry_run_header) and dry_run_header.lower() == "true"


def is_dry_run_effect_call(
    dry_run_header: Optional[str],
    tool_name: str,
    effect_tools: list[str],
    tool_def: Any = None,
) -> bool:
    """Return whether a tool call must be answered with a dry-run response.

    The contract is per tool name, so every transport must use this decision.
    ``tool_def`` (the MCP tool definition) only matters when ``effect_tools``
    contains "auto"; without it, auto classification falls back to the name.
    """
    if not is_dry_run_requested(dry_run_header):
        return False
    return is_effect_tool(tool_name, tool_def, effect_tools)


TGI_ENABLED = os.environ.get("TGI_URL", None) is not None


def _load_env_mapping(env_name: str) -> dict:
    raw = os.environ.get(env_name)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception as e:
        print(f"Error parsing {env_name}: {e}")
        return {}
    if not isinstance(parsed, dict):
        print(f"Error parsing {env_name}: expected a JSON object mapping")
        return {}
    return parsed


def _read_schema_files(schemas: dict) -> dict:
    """A value that is a string is a path to the schema's JSON file."""
    for tool_name, schema_or_path in schemas.items():
        if isinstance(schema_or_path, str):
            try:
                with open(schema_or_path, "r") as f:
                    schemas[tool_name] = json.load(f)
            except Exception as e:
                print(
                    f"Error loading schema for {tool_name} from {schema_or_path}: {e}"
                )
    return schemas


def _load_tool_output_schemas():
    # Backwards compatibility: support legacy singular env name too.
    schemas = _load_env_mapping("TOOL_OUTPUT_SCHEMA")
    schemas.update(_load_env_mapping("TOOL_OUTPUT_SCHEMAS"))
    return _read_schema_files(schemas)


TOOL_OUTPUT_SCHEMAS = _load_tool_output_schemas()

# Tool name -> a JSON schema fragment merged into the input schema the server
# declares for that tool (objects merge key by key, anything else replaces).
# For a server whose own schema is too loose, e.g. a mail tool that accepts a
# message without recipients.
TOOL_INPUT_SCHEMAS = _read_schema_files(_load_env_mapping("TOOL_INPUT_SCHEMAS"))


def _canonicalize_tool_name(tool_name: str) -> str:
    if not isinstance(tool_name, str):
        return ""
    parts = re.split(r"[^a-z0-9]+", tool_name.lower())
    normalized = []
    for part in parts:
        if not part:
            continue
        if len(part) > 3 and part.endswith("ies"):
            part = f"{part[:-3]}y"
        elif len(part) > 3 and part.endswith("s") and not part.endswith("ss"):
            part = part[:-1]
        normalized.append(part)
    return "-".join(normalized)


def get_tool_output_schema(tool_name: str):
    """Get output schema by exact match first, then canonicalized alias match.

    In multi-server mode the current server's own schemas take precedence.
    """
    if not isinstance(tool_name, str) or not tool_name:
        return None

    schemas = current_tool_output_schemas(TOOL_OUTPUT_SCHEMAS)
    exact = schemas.get(tool_name)
    if exact is not None:
        return exact

    canonical_name = _canonicalize_tool_name(tool_name)
    if not canonical_name:
        return None

    matched_schema = None
    for name, schema in schemas.items():
        if _canonicalize_tool_name(name) != canonical_name:
            continue
        if matched_schema is not None and matched_schema != schema:
            return None
        matched_schema = schema
    return matched_schema


DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", os.environ.get("TGI_MODEL_NAME", ""))
OAUTH_ENV = os.environ.get("OAUTH_ENV", "")
HOST = os.environ.get("HOSTNAME", "")
PORT = os.environ.get("PORT", "")

TGI_MODEL_NAME = os.getenv("TGI_MODEL_NAME", os.environ.get("DEFAULT_MODEL", ""))


def normalize_tgi_conversation_mode(value: str | None) -> str:
    mode = (value or "").strip().lower()
    if mode in (
        "",
        "chat/completions",
        "/chat/completions",
        "chat",
        "chat_completions",
    ):
        return "chat/completions"
    if mode in ("responses", "/responses"):
        return "responses"
    return "chat/completions"


TGI_CONVERSATION_MODE = normalize_tgi_conversation_mode(
    os.getenv("TGI_CONVERSATION_MODE", "chat/completions")
)

TOOL_CHUNK_SIZE = int(os.getenv("TOOL_CHUNK_SIZE", "10000"))

LLM_MAX_PAYLOAD_BYTES = int(os.getenv("LLM_MAX_PAYLOAD_BYTES", "120000"))
DUMMY_DATA_TOOL_SAMPLE_TIMEOUT_SECONDS = float(
    os.getenv("DUMMY_DATA_TOOL_SAMPLE_TIMEOUT_SECONDS", "10")
)
DUMMY_DATA_ERROR_CONTEXT_MAX_BYTES = int(
    os.getenv("DUMMY_DATA_ERROR_CONTEXT_MAX_BYTES", "8000")
)

OTLP_ENDPOINT = os.getenv("OTLP_ENDPOINT")
OTLP_HEADERS = os.getenv("OTLP_HEADERS", "")

AUTH_BASE_URL = os.getenv("AUTH_BASE_URL", "")
AUTH_PROVIDER = os.getenv("AUTH_PROVIDER", "keycloak").lower()
KEYCLOAK_PROVIDER_ALIAS = os.getenv("KEYCLOAK_PROVIDER_ALIAS", "")
# Hosted: INXM's central OAuth broker (BASE_URL + API_BASE_PATH, https). A
# provider alias its public catalog lists gets its token there instead of
# from Keycloak (app/oauth/ops_broker.py); app-mcp-manager sets it.
OPS_AUTH_BROKER_URL = os.getenv("OPS_AUTH_BROKER_URL", "")
KEYCLOAK_REALM = os.getenv("KEYCLOAK_REALM", "inxm")
KEYCLOAK_PROVIDER_REFRESH_MODE = os.getenv(
    "KEYCLOAK_PROVIDER_REFRESH_MODE", "oidc"
).lower()

# AUTH_PROVIDER=user-api-key: each user stores their own API key for this
# connection in app-auth-tokens; the bridge fetches it per request-user via
# the internal API and sends it to the remote MCP.
MCP_CONNECTION_ID = os.getenv("MCP_CONNECTION_ID", "")
AUTH_TOKENS_INTERNAL_URL = os.getenv("AUTH_TOKENS_INTERNAL_URL", "")
INTERNAL_API_SECRET = os.getenv("INTERNAL_API_SECRET", "")
# Clients whose tokens may release stored user credentials (matched against
# azp, falling back to aud). REQUIRED for AUTH_PROVIDER=user-api-key — with
# no allowlist the retriever fails closed rather than trusting any client
# in the realm.
USER_API_KEY_ALLOWED_CLIENTS = [
    c.strip()
    for c in os.getenv("USER_API_KEY_ALLOWED_CLIENTS", "").split(",")
    if c.strip()
]
# Exact expected issuer; defaults to the configured realm's issuer URL.
KEYCLOAK_ISSUER = os.getenv("KEYCLOAK_ISSUER", "")

AUTH_ALLOW_UNSAFE_CERT = os.getenv("AUTH_ALLOW_UNSAFE_CERT", "false").lower() == "true"

# AUTH_PROVIDER=token-exchange: before calling the remote MCP, swap the
# caller's token for one meant only for TOKEN_EXCHANGE_AUDIENCE (OAuth 2.0
# Token Exchange, RFC 8693), signing in as TOKEN_EXCHANGE_CLIENT_ID. Without a
# caller, the client's own token (client_credentials) is used.
# Empty URL: {AUTH_BASE_URL}/realms/{KEYCLOAK_REALM}/protocol/openid-connect/token.
TOKEN_EXCHANGE_URL = os.getenv("TOKEN_EXCHANGE_URL", "")
TOKEN_EXCHANGE_CLIENT_ID = os.getenv("TOKEN_EXCHANGE_CLIENT_ID", "")
TOKEN_EXCHANGE_CLIENT_SECRET = os.getenv("TOKEN_EXCHANGE_CLIENT_SECRET", "")
TOKEN_EXCHANGE_AUDIENCE = os.getenv("TOKEN_EXCHANGE_AUDIENCE", "")
TOKEN_EXCHANGE_TIMEOUT_SECONDS = float(os.getenv("TOKEN_EXCHANGE_TIMEOUT_SECONDS", "5"))
LOG_TOKEN_VALUES = os.getenv("LOG_TOKEN_VALUES", "false").lower() == "true"

# AUTH_PROVIDER=gcp-metadata: fetch a fresh GCP service-account identity
# token from the local metadata server on every connection (no persistence).
# Only reachable when running on GCE/Cloud Run/GKE.
GCP_METADATA_SERVER_URL = os.getenv(
    "GCP_METADATA_SERVER_URL", "http://metadata.google.internal"
)
# Audience for the identity token. Empty (default) falls back to
# MCP_REMOTE_SERVER, matching Cloud Run's own --audiences=<service-url>
# convention. Override if the remote server validates against origin only.
GCP_METADATA_IDENTITY_AUDIENCE = os.getenv("GCP_METADATA_IDENTITY_AUDIENCE", "")
GCP_METADATA_TOKEN_TIMEOUT_SECONDS = float(
    os.getenv("GCP_METADATA_TOKEN_TIMEOUT_SECONDS", "3")
)

# AUTH_PROVIDER=azure-metadata: fetch a fresh OAuth2 access token for a
# resource from Azure's Instance Metadata Service on every connection (no
# persistence). Only reachable when running on an Azure resource with a
# managed identity assigned.
AZURE_METADATA_SERVER_URL = os.getenv(
    "AZURE_METADATA_SERVER_URL", "http://169.254.169.254"
)
# Resource/audience for the token. Empty (default) falls back to
# MCP_REMOTE_SERVER.
AZURE_METADATA_IDENTITY_RESOURCE = os.getenv("AZURE_METADATA_IDENTITY_RESOURCE", "")
# Client ID of a user-assigned managed identity. Empty (default) uses the
# resource's system-assigned managed identity.
AZURE_METADATA_CLIENT_ID = os.getenv("AZURE_METADATA_CLIENT_ID", "")
AZURE_METADATA_TOKEN_TIMEOUT_SECONDS = float(
    os.getenv("AZURE_METADATA_TOKEN_TIMEOUT_SECONDS", "3")
)

# AUTH_PROVIDER=aws-metadata: read the IRSA/EKS Pod Identity OIDC token from
# the file path in the standard AWS_WEB_IDENTITY_TOKEN_FILE env var on every
# connection (no persistence, no bridge-specific config — EKS sets this
# automatically). Unlike GCP/Azure this is a file read, not a metadata-
# server HTTP call: AWS's IMDS hands out SigV4 signing credentials, not a
# portable bearer token for an arbitrary external audience.

MCP_SESSION_MANAGER = os.getenv("MCP_SESSION_MANAGER", "InMemorySessionManager")
MCP_GROUP_DATA_ACCESS_TEMPLATE = os.getenv(
    "MCP_GROUP_DATA_ACCESS_TEMPLATE", "g/{group_id}"
)
MCP_USER_DATA_ACCESS_TEMPLATE = os.getenv(
    "MCP_USER_DATA_ACCESS_TEMPLATE", "u/{user_id}"
)
MCP_SHARED_DATA_ACCESS_TEMPLATE = os.getenv(
    "MCP_SHARED_DATA_ACCESS_TEMPLATE", "shared/{shared_id}"
)

MCP_REMOTE_SERVER = os.getenv("MCP_REMOTE_SERVER", "")
MCP_REMOTE_MAX_CONCURRENT_SESSIONS = int(
    os.getenv("MCP_REMOTE_MAX_CONCURRENT_SESSIONS", "0")
)
MCP_REMOTE_ADMISSION_TIMEOUT_SECONDS = float(
    os.getenv("MCP_REMOTE_ADMISSION_TIMEOUT_SECONDS", "30")
)
# A persistent session holds its remote admission slot until it closes. Close
# it after this many idle seconds so sessions nobody closes (CLI, scripts)
# cannot exhaust admission. Only applies while remote admission is enabled.
MCP_REMOTE_ADMISSION_IDLE_SECONDS = float(
    os.getenv("MCP_REMOTE_ADMISSION_IDLE_SECONDS", "300")
)
# OTLP JSON trace query URL template ("{trace_id}" placeholder) for the
# group-gated paginated span overlay only. Validated here so a bad template
# fails startup, not the first request.
TRACE_QUERY_URL = trace_query_url(os.getenv("TRACE_QUERY_URL", ""))
MCP_REMOTE_SCOPE = os.getenv("MCP_REMOTE_SCOPE", "")
MCP_REMOTE_REDIRECT_URI = os.getenv(
    "MCP_REMOTE_REDIRECT_URI", "https://localhost/unused-callback"
)
MCP_REMOTE_CLIENT_ID = os.getenv("MCP_REMOTE_CLIENT_ID", "")
MCP_REMOTE_CLIENT_SECRET = os.getenv("MCP_REMOTE_CLIENT_SECRET", "")
MCP_REMOTE_BEARER_TOKEN = os.getenv("MCP_REMOTE_BEARER_TOKEN", "")
MCP_REMOTE_ANON_BEARER_TOKEN = os.getenv("MCP_REMOTE_ANON_BEARER_TOKEN", "")
# HTTP proxy for upstream remote MCP traffic (e.g. a Tailscale connector's
# outbound proxy into a private tailnet). Per server via `settings`.
MCP_REMOTE_PROXY_URL = remote_proxy_url(os.getenv("MCP_REMOTE_PROXY_URL", ""))
# Upper bound on remote transport teardown. An unbounded close wedged inside a
# cancelled scope busy-loops anyio's cancellation delivery (permanent CPU spin).
MCP_REMOTE_TEARDOWN_TIMEOUT_SECONDS = float(
    os.getenv("MCP_REMOTE_TEARDOWN_TIMEOUT_SECONDS", "10")
)
# Header carrying the auth token towards the remote MCP server. Gateways like
# Azure APIM behind an ESB may expect the credential in a custom header (e.g.
# esb-subscription-key) instead of Authorization.
MCP_REMOTE_AUTH_HEADER_NAME = os.getenv("MCP_REMOTE_AUTH_HEADER_NAME", "Authorization")
# Format of the auth header value. Placeholders: {token}, {token_type}.
# Empty (default) means "{token_type} {token}"; use "{token}" to send the raw
# credential without a Bearer prefix (typical for subscription keys).
MCP_REMOTE_AUTH_HEADER_VALUE_TEMPLATE = os.getenv(
    "MCP_REMOTE_AUTH_HEADER_VALUE_TEMPLATE", ""
)
MCP_REMOTE_SERVER_FORWARD_HEADERS = [
    h.strip()
    for h in os.getenv("MCP_REMOTE_SERVER_FORWARD_HEADERS", "").split(",")
    if h.strip()
]

# Baggage keys the bridge may propagate to downstream MCP servers via _meta.
# Empty (default) forwards no baggage at all: arbitrary baggage can carry
# identity or request content and must never be forwarded wholesale.
# Deployments opt keys in explicitly (e.g. "tenant.id,group.id").
MCP_TRACE_BAGGAGE_ALLOWLIST = [
    b.strip()
    for b in os.getenv("MCP_TRACE_BAGGAGE_ALLOWLIST", "").split(",")
    if b.strip()
]

# Groups a caller's token must carry (any of) to use this bridge instance at
# all. Empty (default) disables the gate. Deployments whose downstream data
# must stay restricted to an operator group set this so the bridge itself —
# not only its ingress — enforces the authorization boundary: an
# authenticated caller outside these groups gets 403 before any downstream
# contact. Group membership is read from VERIFIED claims only (signature via
# the realm JWKS, expiry and exact issuer): the
# bridge accepts direct Bearer tokens, so a forged unsigned token must never
# pass this gate.
BRIDGE_REQUIRED_GROUPS = [
    g.strip() for g in os.getenv("BRIDGE_REQUIRED_GROUPS", "").split(",") if g.strip()
]
# Keycloak `sub` values allowed to use this bridge instance (or, per server,
# one `MCP_SERVERS` entry). Empty (default) means unrestricted. Checked after
# BRIDGE_REQUIRED_GROUPS on the same VERIFIED claims; both must pass. The
# manager sets it per server for a personal connection so only its owner
# reaches it.
BRIDGE_ALLOWED_USERS = [
    u.strip() for u in os.getenv("BRIDGE_ALLOWED_USERS", "").split(",") if u.strip()
]
# Callers from many issuers that share an address pattern
# (app/oauth/trusted_issuers.py). Comma-separated issuer patterns, where `*`
# stands for exactly one DNS label, e.g.
# https://*.auth.example.com/realms/main. Empty (default) turns the check off.
# When set, every MCP request needs a token from a matching issuer, checked
# before any other caller gate.
TRUSTED_ISSUERS = [
    p.strip() for p in os.getenv("TRUSTED_ISSUERS", "").split(",") if p.strip()
]
# The audience (`aud`) every such token must name.
TRUSTED_ISSUER_AUDIENCE = os.getenv("TRUSTED_ISSUER_AUDIENCE", "")
# Clients allowed to have requested the token (`azp`).
TRUSTED_ISSUER_CLIENTS = [
    c.strip() for c in os.getenv("TRUSTED_ISSUER_CLIENTS", "").split(",") if c.strip()
]
# Allowed clock skew when checking expiry.
TRUSTED_ISSUER_CLOCK_LEEWAY_SECONDS = int(
    os.getenv("TRUSTED_ISSUER_CLOCK_LEEWAY_SECONDS", "60")
)
# How long a failed key fetch is remembered, so tokens naming unreachable
# issuers can't make the bridge flood DNS or the issuer with lookups.
TRUSTED_ISSUER_KEY_FAILURE_SECONDS = int(
    os.getenv("TRUSTED_ISSUER_KEY_FAILURE_SECONDS", "30")
)
# Ceiling on the JSON-encoded size of a downstream tool result. 0 disables
# the check. Some downstream MCP servers enforce count-based limits, which do
# not bound every serialized response, so the bridge has its own byte cap.
MCP_MAX_RESPONSE_BYTES = int(os.getenv("MCP_MAX_RESPONSE_BYTES", "0"))

# Serve every request on a transient downstream session: /session/start spawns
# nothing and session ids are ignored. For stdio servers whose per-session
# subprocess is expensive, and for deployments with more than one replica
# (sessions live in pod memory).
MCP_SESSIONLESS = os.getenv("MCP_SESSIONLESS", "false").lower() == "true"

# Close sessions nobody used for this many seconds. 0 keeps a session until
# /session/close, which clients that never close (CLI, scripts) leak.
MCP_SESSION_IDLE_TIMEOUT_SECONDS = float(
    os.getenv("MCP_SESSION_IDLE_TIMEOUT_SECONDS", "0")
)

MCP_PROTOCOL_NEGOTIATION = (
    os.getenv("MCP_PROTOCOL_NEGOTIATION", "legacy").strip().lower()
)

# Per-call timeout towards the downstream MCP server. 0 keeps SDK defaults.
MCP_TOOL_TIMEOUT_SECONDS = float(os.getenv("MCP_TOOL_TIMEOUT_SECONDS", "0"))

# Discovery also runs before a tool call (argument decoration and SDK output
# schemas). Bound it separately so it cannot consume a caller's entire tool
# request deadline before the actual tool is even sent. 0 opts out.
MCP_DISCOVERY_TIMEOUT_SECONDS = float(os.getenv("MCP_DISCOVERY_TIMEOUT_SECONDS", "20"))


def _parse_map_header_to_input(raw: str) -> dict:
    mapping: dict = {}
    if not raw:
        return mapping
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" in entry:
            key, val = entry.split("=", 1)
            key = key.strip()
            val = val.strip()
            if key and val:
                mapping[key] = val
    return mapping


MCP_MAP_HEADER_TO_INPUT = _parse_map_header_to_input(
    os.getenv("MCP_MAP_HEADER_TO_INPUT", "")
)


def per_server_float(name: str, default: float) -> float:
    raw = current_setting(name)
    return default if raw is None else float(raw)


def per_server_int(name: str, default: int) -> int:
    raw = current_setting(name)
    return default if raw is None else int(raw)


def per_server_str(name: str, default: str) -> str:
    raw = current_setting(name)
    return default if raw is None else raw


def per_server_list(name: str, default: list) -> list:
    raw = current_setting(name)
    if raw is None:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


def per_server_header_map(default: dict) -> dict:
    raw = current_setting("MCP_MAP_HEADER_TO_INPUT")
    return default if raw is None else _parse_map_header_to_input(raw)


def _load_generated_ui_gateway_role_args() -> dict:
    """Load role->args template mapping for gateway discovery calls."""
    raw = os.getenv("GENERATED_UI_GATEWAY_ROLE_ARGS", "")
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except Exception as e:
        print(f"Error parsing GENERATED_UI_GATEWAY_ROLE_ARGS: {e}")
        return {}

    if not isinstance(parsed, dict):
        print("Error parsing GENERATED_UI_GATEWAY_ROLE_ARGS: expected a JSON object")
        return {}

    allowed_roles = {"list_servers", "list_tools", "get_tool", "call_tool"}
    role_args: dict = {}
    for role, args_template in parsed.items():
        role_name = str(role)
        if role_name not in allowed_roles:
            print(
                "Ignoring unknown role in GENERATED_UI_GATEWAY_ROLE_ARGS: "
                f"{role_name}"
            )
            continue
        if not isinstance(args_template, dict):
            print(
                "Ignoring non-object args template in GENERATED_UI_GATEWAY_ROLE_ARGS "
                f"for role {role_name}"
            )
            continue
        role_args[role_name] = args_template

    return role_args


def _parse_generated_ui_gateway_server_id_fields(raw: str) -> list[str]:
    """Parse comma-separated field paths used to derive gateway server IDs."""
    default_fields = [
        "server_id",
        "server",
        "meta.server_id",
        "meta.server",
        "mcp_server_id",
        "meta.mcp_server_id",
        "url",
        "meta.url",
    ]
    if not raw:
        return default_fields

    parsed: list[str] = [item.strip() for item in raw.split(",") if item.strip()]
    return parsed or default_fields


def normalize_workflow_db_backend(value: str | None) -> str:
    backend = (value or "").strip().lower()
    if backend in ("", "sqlite"):
        return "sqlite"
    if backend == "postgres":
        return "postgres"
    raise ValueError(
        f"Invalid WORKFLOW_DB_BACKEND '{value}'. Expected 'sqlite' or 'postgres'."
    )


@dataclass(frozen=True)
class WorkflowDBSettings:
    backend: str
    db_path: Path | None = None
    database_url: str | None = None


def resolve_workflow_db_settings(default_sqlite_path: str | Path) -> WorkflowDBSettings:
    backend = normalize_workflow_db_backend(os.getenv("WORKFLOW_DB_BACKEND", "sqlite"))
    if backend == "postgres":
        database_url = os.getenv("WORKFLOW_DATABASE_URL", "").strip()
        if not database_url:
            raise ValueError(
                "WORKFLOW_DATABASE_URL is required when WORKFLOW_DB_BACKEND=postgres."
            )
        return WorkflowDBSettings(backend=backend, database_url=database_url)

    db_path = os.getenv("WORKFLOW_DB_PATH", "").strip() or str(default_sqlite_path)
    return WorkflowDBSettings(backend=backend, db_path=Path(db_path))


GENERATED_UI_PROMPT_DUMP = os.getenv("GENERATED_UI_PROMPT_DUMP", "")

APP_CONVERSATIONAL_UI_ENABLED = (
    os.getenv("APP_CONVERSATIONAL_UI_ENABLED", "false").lower() == "true"
)
APP_UI_SESSION_TTL_MINUTES = int(os.getenv("APP_UI_SESSION_TTL_MINUTES", "120"))
APP_UI_PATCH_ENABLED = os.getenv("APP_UI_PATCH_ENABLED", "true").lower() == "true"
APP_UI_PATCH_ONLY = os.getenv("APP_UI_PATCH_ONLY", "true").lower() == "true"
APP_UI_PATCH_RETRIES = int(os.getenv("APP_UI_PATCH_RETRIES", "2"))
APP_UI_PATCH_FIX_ATTEMPTS = int(os.getenv("APP_UI_PATCH_FIX_ATTEMPTS", "3"))
GENERATED_UI_FIX_CODE_FIRST = (
    os.getenv("GENERATED_UI_FIX_CODE_FIRST", "true").lower() == "true"
)
GENERATED_UI_TOOL_TEXT_CAP = int(os.getenv("GENERATED_UI_TOOL_TEXT_CAP", "4000"))
GENERATED_UI_READ_ONLY_STREAK_LIMIT = int(
    os.getenv("GENERATED_UI_READ_ONLY_STREAK_LIMIT", "4")
)
GENERATED_UI_INCLUDE_OUTPUT_SCHEMA = (
    os.getenv("GENERATED_UI_INCLUDE_OUTPUT_SCHEMA", "false").lower() == "true"
)
GENERATED_UI_EXPLORE_TOOLS = (
    os.getenv("GENERATED_UI_EXPLORE_TOOLS", "false").lower() == "true"
)
GENERATED_UI_EXPLORE_TOOLS_MAX_CALLS = int(
    os.getenv("GENERATED_UI_EXPLORE_TOOLS_MAX_CALLS", "5")
)
# Gateway tool-name mapping – override when the MCP gateway uses different
# names for the four canonical gateway roles.
GENERATED_UI_GATEWAY_LIST_SERVERS = os.getenv(
    "GENERATED_UI_GATEWAY_LIST_SERVERS", "get_servers"
)
GENERATED_UI_GATEWAY_LIST_TOOLS = os.getenv(
    "GENERATED_UI_GATEWAY_LIST_TOOLS", "get_tools"
)
GENERATED_UI_GATEWAY_GET_TOOL = os.getenv("GENERATED_UI_GATEWAY_GET_TOOL", "get_tool")
GENERATED_UI_GATEWAY_CALL_TOOL = os.getenv(
    "GENERATED_UI_GATEWAY_CALL_TOOL", "call_tool"
)
GENERATED_UI_GATEWAY_ROLE_ARGS = _load_generated_ui_gateway_role_args()
GENERATED_UI_GATEWAY_PROMPT_ARG_MAX_CHARS = int(
    os.getenv("GENERATED_UI_GATEWAY_PROMPT_ARG_MAX_CHARS", "800")
)
GENERATED_UI_GATEWAY_SERVER_ID_FIELDS = _parse_generated_ui_gateway_server_id_fields(
    os.getenv("GENERATED_UI_GATEWAY_SERVER_ID_FIELDS", "")
)
GENERATED_UI_GATEWAY_SERVER_ID_URL_REGEX = os.getenv(
    "GENERATED_UI_GATEWAY_SERVER_ID_URL_REGEX",
    r"/api/(?P<server_id>[^/]+)/tools/[^/?#]+",
)
GENERATED_UI_MAX_HISTORY_ENTRIES = int(
    os.getenv("GENERATED_UI_MAX_HISTORY_ENTRIES", "6")
)
GENERATED_UI_MAX_HISTORY_BYTES = int(
    os.getenv("GENERATED_UI_MAX_HISTORY_BYTES", "18000")
)
GENERATED_UI_MAX_RUNTIME_EXCHANGES = int(
    os.getenv("GENERATED_UI_MAX_RUNTIME_EXCHANGES", "4")
)
GENERATED_UI_MAX_RUNTIME_CONSOLE_EVENTS = int(
    os.getenv("GENERATED_UI_MAX_RUNTIME_CONSOLE_EVENTS", "8")
)
GENERATED_UI_MAX_RUNTIME_BYTES = int(
    os.getenv("GENERATED_UI_MAX_RUNTIME_BYTES", "18000")
)
GENERATED_UI_MAX_TOOLS = int(os.getenv("GENERATED_UI_MAX_TOOLS", "12"))
GENERATED_UI_MAX_TOOLS_BYTES = int(os.getenv("GENERATED_UI_MAX_TOOLS_BYTES", "45000"))
GENERATED_UI_MAX_MESSAGE_PAYLOAD_BYTES = int(
    os.getenv("GENERATED_UI_MAX_MESSAGE_PAYLOAD_BYTES", "32000")
)

WORKFLOW_DB_BACKEND = os.getenv("WORKFLOW_DB_BACKEND", "sqlite")
WORKFLOW_DB_PATH = os.getenv("WORKFLOW_DB_PATH", "")
WORKFLOW_DATABASE_URL = os.getenv("WORKFLOW_DATABASE_URL", "")
WORKFLOW_MAX_PARALLEL_AGENTS = int(os.getenv("WORKFLOW_MAX_PARALLEL_AGENTS", "4"))


def get_tool_input_schema_patch(tool_name: str):
    """The fragment merged into a tool's input schema, by exact name.

    In multi-server mode the current server's own fragments take precedence.
    """
    if not isinstance(tool_name, str) or not tool_name:
        return None
    patch = current_tool_input_schemas(TOOL_INPUT_SCHEMAS).get(tool_name)
    return patch if isinstance(patch, dict) else None
