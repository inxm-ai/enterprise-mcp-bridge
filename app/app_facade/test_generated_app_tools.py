import asyncio
import json
import os
import time

import jwt
import pytest
from mcp import types

from app.app_facade import generated_app_tools as ui_tools
from app.app_facade import route
from app.app_facade.generated_service import GeneratedUIService
from app.app_facade.generated_storage import GeneratedUIStorage
from app.utils.mcp_apps import APP_MIME_TYPE

PAGE = "<!doctype html><p>Berlin</p>"


def token(user):
    return jwt.encode({"sub": user}, "x" * 32, algorithm="HS256")


class FakeServer:
    """The proxied MCP server, recording the calls that reach it."""

    def __init__(self):
        self.calls = []

    async def list_tools(self):
        return [
            types.Tool(name="get_weather", input_schema={"type": "object"}),
            types.Tool(name="send_alert", input_schema={"type": "object"}),
        ]

    async def call_tool(self, name, args=None, *rest, **kwargs):
        self.calls.append(name)
        return types.CallToolResult(content=[])

    async def read_resource(self, uri):
        return f"downstream {uri}"


class FakePipeline:
    """Stands in for the model: saves a page, or fails when told to."""

    def __init__(self, storage):
        self.storage = storage
        self.error = None
        self.release = asyncio.Event()
        self.release.set()
        self.sessions = []

    async def _run(self, *, session, scope, ui_id, name, prompt, **_):
        self.sessions.append(session)
        yield b'event: log\ndata: {"message": "Phase 1"}\n\n'
        await self.release.wait()
        if self.error:
            yield f'event: error\ndata: {json.dumps({"error": self.error})}\n\n'.encode()
            return
        self.storage.write(
            scope, ui_id, name, {"current": {"html": {"page": PAGE}}, "prompt": prompt}
        )
        yield b'event: done\ndata: {"status": "created"}\n\ndata: [DONE]\n\n'

    stream_generate_ui = _run
    stream_update_ui = _run


class FakeService:
    def __init__(self, folder):
        self.storage = GeneratedUIStorage(folder)
        self.generation_pipeline = FakePipeline(self.storage)

    def get_ui(self, *, scope, actor, ui_id, name, expand):
        return self.storage.read(scope, ui_id, name)


@pytest.fixture
def service(tmp_path, monkeypatch):
    service = FakeService(str(tmp_path))
    monkeypatch.setattr(ui_tools.app_vars, "GENERATED_UI_TOOLS", "true")
    monkeypatch.setattr(route, "_get_generated_service", lambda: service)

    class Session:
        async def __aenter__(self):
            return ui_tools.with_generated_ui_tools(FakeServer(), token("ada"))

        async def __aexit__(self, *_):
            return False

    monkeypatch.setattr(ui_tools, "mcp_session_context", lambda *a, **k: Session())
    return service


def as_user(user, server=None):
    return ui_tools.with_generated_ui_tools(server or FakeServer(), token(user))


async def finish_builds():
    await asyncio.gather(*ui_tools._background_builds)


async def create(delegate, **args):
    result = await delegate.call_tool(
        "create_ui", {"prompt": "Weather in Berlin", "title": "Weather", **args}
    )
    assert not result.is_error, result
    return result.structured_content


def test_without_the_setting_the_server_is_left_alone(monkeypatch):
    monkeypatch.setattr(ui_tools.app_vars, "GENERATED_UI_TOOLS", "false")
    server = FakeServer()
    assert ui_tools.with_generated_ui_tools(server, None) is server


@pytest.mark.asyncio
async def test_the_listing_names_a_readable_app_resource(service):
    delegate = as_user("ada")
    tools = {tool.name: tool for tool in await delegate.list_tools()}
    assert "get_weather" in tools
    assert tools["ui_extract"].meta["ui"]["visibility"] == ["app"]
    uri = tools["create_ui"].meta["ui"]["resourceUri"]
    resource = (await delegate.read_resource(uri)).contents[0]
    assert resource.mime_type == APP_MIME_TYPE
    assert resource.meta["ui"]["csp"]["resourceDomains"]
    assert "{{" not in resource.text


def test_only_changing_a_ui_needs_the_persons_approval():
    asks = {t.name for t in ui_tools.ui_tools() if not t.annotations.read_only_hint}
    assert asks == {ui_tools.UPDATE_TOOL}


@pytest.mark.asyncio
async def test_a_created_ui_builds_in_the_background_and_can_be_opened(service):
    service.generation_pipeline.release.clear()
    delegate = as_user("ada")
    state = await create(delegate)
    assert state["status"] == "building"

    service.generation_pipeline.release.set()
    await finish_builds()
    done = (
        await delegate.call_tool("ui_status", {"ui": state["ui"]})
    ).structured_content
    assert done["status"] == "ready"
    page = (await delegate.read_resource(state["ui"])).contents[0]
    assert page.text == PAGE
    listed = (await delegate.call_tool("list_uis", {})).structured_content["uis"]
    assert [ui["ui"] for ui in listed] == [state["ui"]]


@pytest.mark.asyncio
async def test_waiting_for_news_ends_when_the_build_does(service, monkeypatch):
    monkeypatch.setattr(ui_tools, "STATUS_POLL_SECONDS", 0.01)
    service.generation_pipeline.release.clear()
    delegate = as_user("ada")
    state = await create(delegate)
    await asyncio.sleep(0)
    seen = state["revision"] + 1  # "Phase 1" is news already seen
    waiting = asyncio.create_task(
        delegate.call_tool("ui_status", {"ui": state["ui"], "after": seen})
    )
    await asyncio.sleep(0.05)
    assert not waiting.done()
    service.generation_pipeline.release.set()
    assert (await waiting).structured_content["status"] == "ready"
    await finish_builds()


@pytest.mark.asyncio
async def test_others_can_open_a_shared_ui_but_not_change_or_list_it(service):
    state = await create(as_user("ada"))
    await finish_builds()
    other = as_user("bob")
    opened = await other.call_tool("open_ui", {"ui": state["ui"]})
    assert opened.structured_content["status"] == "ready"
    changed = await other.call_tool("update_ui", {"ui": state["ui"], "prompt": "x"})
    assert changed.is_error
    listed = await other.call_tool("list_uis", {})
    assert listed.structured_content == {"uis": []}


@pytest.mark.asyncio
async def test_a_copy_belongs_to_whoever_made_it_and_leaves_the_original(service):
    ada, bob = as_user("ada"), as_user("bob")
    original = (await create(ada))["ui"]
    await finish_builds()
    copied = await bob.call_tool("copy_ui", {"ui": original})
    copy = copied.structured_content
    assert (copy["title"], copy["status"]) == ("Weather", "ready")
    assert copy["ui"] != original
    assert (await bob.read_resource(copy["ui"])).contents[0].text == PAGE

    changed = await bob.call_tool("update_ui", {"ui": copy["ui"], "prompt": "Wind"})
    assert not changed.is_error
    await finish_builds()
    uis = {
        user: (await delegate.call_tool("list_uis", {})).structured_content["uis"]
        for user, delegate in (("ada", ada), ("bob", bob))
    }
    assert [ui["ui"] for ui in uis["bob"]] == [copy["ui"]]
    assert [(ui["ui"], ui["revision"]) for ui in uis["ada"]] == [(original, 3)]


@pytest.mark.asyncio
async def test_a_copy_does_not_hand_over_what_the_owner_asked_for(service):
    original = (await create(as_user("ada")))["ui"]
    await finish_builds()
    store = as_user("bob")._store()
    server = store.ui_id
    scope, name = store.parse(original)
    record = service.storage.read(scope, server, name)
    record["metadata"] = {"history": [{"prompt": "private words"}]}
    record["current"]["metadata"] = {"requirements": "private words"}
    service.storage.write(scope, server, name, record)

    copy = await as_user("bob").call_tool("copy_ui", {"ui": original})
    scope, name = store.parse(copy.structured_content["ui"])
    copied = service.storage.read(scope, server, name)
    assert "private words" not in json.dumps(copied)
    # The real service opens and changes only what names its own place.
    GeneratedUIService._assert_scope_consistency(None, copied, scope, name)


@pytest.mark.asyncio
async def test_an_unfinished_ui_cannot_be_copied(service):
    service.generation_pipeline.release.clear()
    state = await create(as_user("ada"))
    refused = await as_user("bob").call_tool("copy_ui", {"ui": state["ui"]})
    assert refused.is_error
    service.generation_pipeline.release.set()
    await finish_builds()


@pytest.mark.asyncio
async def test_a_failed_change_keeps_the_version_before_it(service):
    delegate = as_user("ada")
    state = await create(delegate)
    await finish_builds()
    service.generation_pipeline.error = "tests failed"
    await delegate.call_tool("update_ui", {"ui": state["ui"], "prompt": "Add wind"})
    await finish_builds()
    status = await delegate.call_tool("ui_status", {"ui": state["ui"]})
    assert status.structured_content["status"] == "failed"
    assert status.structured_content["progress"] == "tests failed"
    opened = await delegate.call_tool("open_ui", {"ui": state["ui"]})
    assert opened.structured_content["status"] == "ready"


@pytest.mark.asyncio
async def test_a_build_cut_off_by_a_restart_counts_as_failed(service):
    service.generation_pipeline.release.clear()
    delegate = as_user("ada")
    state = await create(delegate)
    await asyncio.sleep(0)
    for build in ui_tools._background_builds:
        build.cancel()
    await asyncio.gather(*ui_tools._background_builds, return_exceptions=True)
    store = delegate._store()
    scope, name = store.parse(state["ui"])
    store.write(scope, name, status="building")
    long_ago = time.time() - ui_tools.STALE_SECONDS - 1
    os.utime(store._state_path(scope, name), (long_ago, long_ago))
    status = await delegate.call_tool("ui_status", {"ui": state["ui"]})
    assert status.structured_content["status"] == "failed"


@pytest.mark.asyncio
async def test_a_build_runs_only_clearly_read_only_tools_for_real(service, monkeypatch):
    """The generator samples tools with made-up arguments; a write must not run."""

    async def simulated(session, tool, args):
        return f"simulated {tool['name']}"

    monkeypatch.setattr(ui_tools, "get_tool_dry_run_response", simulated)
    server = FakeServer()
    session = ui_tools._BuildSession(server)
    assert await session.call_tool("send_alert", {}, None) == "simulated send_alert"
    await session.call_tool("get_weather", {}, None)
    assert server.calls == ["get_weather"]


@pytest.mark.asyncio
async def test_a_build_does_not_see_the_ui_tools(service):
    await create(as_user("ada"))
    await finish_builds()
    names = {t.name for t in await service.generation_pipeline.sessions[0].list_tools()}
    assert names == {"get_weather", "send_alert"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri", ["ui://generated/", "ui://generated/u1/../../etc", "ui://generated/u1/nope"]
)
async def test_an_unknown_address_is_an_error(service, uri):
    result = await as_user("ada").call_tool("open_ui", {"ui": uri})
    assert result.is_error


@pytest.mark.asyncio
async def test_other_tools_and_resources_reach_the_server(service):
    server = FakeServer()
    delegate = as_user("ada", server)
    await delegate.call_tool("get_weather", {}, None)
    assert server.calls == ["get_weather"]
    assert await delegate.read_resource("ui://other/x") == "downstream ui://other/x"
