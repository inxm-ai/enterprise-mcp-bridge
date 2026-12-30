"""`GET /tools` answered from the cache instead of a new server start."""

import json
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import routes
from app.oauth.user_info import CallerNotAuthorizedError
from app.server import app
from app.session_manager import session_context as sc


@pytest.fixture
def starts(monkeypatch, tmp_path):
    """Counts server starts; the server offers one tool."""
    count = []

    @asynccontextmanager
    async def fake_session(*_args, **_kwargs):
        count.append(1)

        async def list_tools():
            return SimpleNamespace(
                tools=[{"name": "convert", "inputSchema": {"type": "object"}}]
            )

        yield SimpleNamespace(list_tools=list_tools)

    monkeypatch.setattr(sc, "mcp_session", fake_session)
    monkeypatch.setattr(routes, "mcp_session", fake_session)
    monkeypatch.setattr(sc, "TOOLS_CACHE_FILE", tmp_path / "tools.json")
    monkeypatch.setattr(sc, "TOOLS_CACHE_LOCK_FILE", tmp_path / "tools.lock")
    monkeypatch.setattr(sc.app_vars, "MCP_TOOLS_CACHE_TTL_SECONDS", 60.0)
    monkeypatch.setattr(sc.app_vars, "MCP_REMOTE_SERVER", "")
    monkeypatch.delenv("OAUTH_ENV", raising=False)
    return count


@pytest.fixture
def client():
    return TestClient(app)


def test_the_second_listing_starts_no_server(starts, client):
    first = client.get("/tools")
    second = client.get("/tools")
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert first.json()[0]["name"] == "convert"
    assert len(starts) == 1


def test_the_startup_probe_fills_the_cache(starts, client):
    assert client.get("/healthz/child").status_code == 200
    assert client.get("/tools").json()[0]["name"] == "convert"
    assert len(starts) == 1


def test_a_tool_with_annotations_is_cached_as_it_was_listed(
    starts, client, monkeypatch
):
    monkeypatch.setattr(sc.app_vars, "GENERATED_UI_TOOLS", "true")
    first, second = client.get("/tools").json(), client.get("/tools").json()
    assert len(starts) == 1
    assert first == second
    create = next(tool for tool in second if tool["name"] == "create_ui")
    assert create["annotations"]["readOnlyHint"] is True


def test_the_startup_probe_caches_the_bridges_own_tools_too(
    starts, client, monkeypatch
):
    monkeypatch.setattr(sc.app_vars, "GENERATED_UI_TOOLS", "true")
    assert client.get("/healthz/child").status_code == 200
    names = [tool["name"] for tool in client.get("/tools").json()]
    assert names[0] == "convert" and "create_ui" in names
    assert len(starts) == 1


def test_an_expired_list_is_fetched_again(starts, client, tmp_path):
    client.get("/tools")
    old = time.time() - 61
    os.utime(tmp_path / "tools.json", (old, old))
    client.get("/tools")
    assert len(starts) == 2


def test_off_by_default(starts, client, monkeypatch, tmp_path):
    monkeypatch.setattr(sc.app_vars, "MCP_TOOLS_CACHE_TTL_SECONDS", 0.0)
    client.get("/tools")
    client.get("/tools")
    assert len(starts) == 2
    assert not (tmp_path / "tools.json").exists()


def test_a_refused_caller_gets_no_cached_list(starts, client, monkeypatch):
    client.get("/tools")

    async def refuse(_token):
        raise CallerNotAuthorizedError(403, "not in the required group")

    monkeypatch.setattr(sc, "ensure_caller_in_required_groups", refuse)
    assert client.get("/tools").status_code == 403


@pytest.mark.parametrize(
    "session,group,headers,env,remote",
    [
        ("sid", None, {}, {}, ""),
        (None, "team", {}, {}, ""),
        (None, None, {"X-Inxm-Memory-Scope": "x"}, {}, ""),
        (None, None, {}, {"OAUTH_ENV": "TOKEN"}, ""),
        (None, None, {}, {}, "https://remote.invalid/mcp"),
    ],
)
def test_a_list_that_can_depend_on_the_caller_is_not_cached(
    starts, monkeypatch, session, group, headers, env, remote
):
    monkeypatch.setattr(sc.app_vars, "MCP_SESSIONLESS", False)
    monkeypatch.setattr(sc.app_vars, "MCP_REMOTE_SERVER", remote)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert sc.tool_listing_cacheable(None, None, None) is not bool(env or remote)
    assert not sc.tool_listing_cacheable(session, group, headers)


def test_the_cached_file_holds_no_caller_data(starts, client, tmp_path):
    client.get("/tools", headers={"X-Auth-Request-Access-Token": "secret"})
    stored = json.loads((tmp_path / "tools.json").read_text())
    assert set(stored) == {"__meta__", "tools"}
    assert "secret" not in json.dumps(stored)
