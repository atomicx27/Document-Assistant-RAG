import importlib
from src import config


def test_mock_flags_when_keys_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)

    importlib.reload(config)
    assert config.IS_MOCK_EMBEDDINGS is True
    assert config.IS_MOCK_GENERATOR is True
    assert config.GEMINI_API_KEY == "mock_key"


def test_mock_flags_when_groq_present_only(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)

    importlib.reload(config)
    assert config.IS_MOCK_EMBEDDINGS is True
    assert config.IS_MOCK_GENERATOR is False
    assert config.LLM_MODEL == "groq/llama-3.1-8b-instant"

    # Restore clean state
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    importlib.reload(config)
