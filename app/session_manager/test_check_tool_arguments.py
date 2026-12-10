import pytest
from types import SimpleNamespace
from unittest.mock import patch
from fastapi import HTTPException
from mcp import types as mcp_types

import app.session_manager.session_context as session_context
from app.routes import run_tool
from app.session_manager.session_context import (
    ToolArgumentsInvalidError,
    check_tool_arguments,
)

DRAFT = mcp_types.Tool(
    name="create-draft-email",
    description="Create a draft",
    inputSchema={
        "type": "object",
        "properties": {
            "body": {
                "type": "object",
                "properties": {"toRecipients": {"type": "array"}},
            }
        },
        "required": ["body"],
    },
)
TOOLS = mcp_types.ListToolsResult(tools=[DRAFT])
NEEDS_RECIPIENT = {
    "create-draft-email": {
        "properties": {
            "body": {
                "required": ["toRecipients"],
                "properties": {"toRecipients": {"minItems": 1}},
            }
        }
    }
}


def test_a_call_breaking_the_tightened_schema_is_refused():
    with patch.dict(session_context.TOOL_INPUT_SCHEMAS, NEEDS_RECIPIENT, clear=True):
        with pytest.raises(ToolArgumentsInvalidError) as refused:
            check_tool_arguments(
                TOOLS, "create-draft-email", {"body": {"toRecipients": []}}
            )
    assert refused.value.tool_name == "create-draft-email"
    assert "body/toRecipients" in refused.value.reason


def test_a_call_matching_the_tightened_schema_passes():
    with patch.dict(session_context.TOOL_INPUT_SCHEMAS, NEEDS_RECIPIENT, clear=True):
        check_tool_arguments(
            TOOLS,
            "create-draft-email",
            {"body": {"toRecipients": [{"emailAddress": {"address": "a@b.example"}}]}},
        )


def test_a_tool_without_a_fragment_is_not_checked():
    with patch.dict(session_context.TOOL_INPUT_SCHEMAS, {}, clear=True):
        # Breaks the server's own schema (no body), which stays the server's to check.
        check_tool_arguments(TOOLS, "create-draft-email", {})


@pytest.mark.asyncio
async def test_the_rest_route_answers_a_refused_call_with_422():
    class Session:
        async def call_tool(self, *_args, **_kwargs):
            raise ToolArgumentsInvalidError("create-draft-email", "body: missing")

    with patch("app.routes.mcp_session_context") as ctx:
        ctx.return_value.__aenter__.return_value = Session()
        # A mock's truthy __aexit__ would swallow the refusal.
        ctx.return_value.__aexit__.return_value = False
        with pytest.raises(HTTPException) as answer:
            await run_tool(
                "create-draft-email",
                request=SimpleNamespace(headers={}),
                x_inxm_mcp_session_header="test-session",
                x_inxm_mcp_session_cookie=None,
                x_inxm_dry_run=None,
                access_token=None,
                args={"body": {}},
                group=None,
            )
    assert answer.value.status_code == 422
    assert answer.value.detail["error"] == "invalid_arguments"
