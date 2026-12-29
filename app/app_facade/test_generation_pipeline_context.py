import pytest

from app.app_facade.generated_service import GeneratedUIService, GeneratedUIStorage
from app.app_facade.generated_types import Actor, Scope


class RecordingLLM:
    def __init__(self):
        self.requests = []

    def stream_completion(self, request, *_):
        self.requests.append(request)
        raise RuntimeError("invalid_api_key")  # not retried: one request is enough


class FakeTGIService:
    prompt_service = None
    tool_service = None

    def __init__(self):
        self.llm_client = RecordingLLM()


@pytest.mark.asyncio
async def test_the_model_is_told_what_the_tools_answer(tmp_path, monkeypatch):
    """A tool's definition loses its output schema on the way to the model."""
    tgi = FakeTGIService()
    service = GeneratedUIService(
        storage=GeneratedUIStorage(str(tmp_path)), tgi_service=tgi
    )
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}

    async def system_prompt(session):
        return "PROMPT"

    async def select(session, tools, prompt):
        return [tool]

    async def prepare(**_):
        return 'export const dummyData = {"get_weather": {"dew_point": 2}}', [tool], 0

    monkeypatch.setattr(service, "_build_system_prompt", system_prompt)
    monkeypatch.setattr(service, "_select_tools", select)
    monkeypatch.setattr(service.generation_pipeline, "_prepare_dummy_data", prepare)
    async for _ in service.generation_pipeline.stream_generate_ui(
        session=None,
        scope=Scope("user", "u1"),
        actor=Actor("u1", []),
        ui_id="s",
        name="n",
        prompt="a page",
        tools=None,
        access_token=None,
    ):
        pass

    assert tgi.llm_client.requests
    sent = " ".join(str(m.content) for m in tgi.llm_client.requests[0].messages)
    assert "dew_point" in sent
