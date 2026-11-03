import pytest

from anthology_rag import cli


@pytest.mark.parametrize(
    ("base_url", "model"),
    [
        ("https://api.mistral.ai/v1", "mistral-small-latest"),
        ("https://api.openai.com/v1", "your-openai-model"),
    ],
)
def test_create_llm_uses_configured_provider_settings(monkeypatch, base_url, model):
    kwargs = {}

    class FakeChatOpenAI:
        def __init__(self, **values):
            kwargs.update(values)

    monkeypatch.setattr(cli, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(cli, "LLM_BASE_URL", base_url)
    monkeypatch.setattr(cli, "LLM_MODEL", model)
    monkeypatch.setattr(cli, "LLM_TEMPERATURE", 0)
    monkeypatch.setattr(cli, "LLM_API_KEY", "test-key")

    cli._create_llm()

    assert kwargs == {
        "base_url": base_url,
        "api_key": "test-key",
        "model": model,
        "temperature": 0,
    }
