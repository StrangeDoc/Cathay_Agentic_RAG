import pytest
from src.config import Settings
from src.llm.mock import MockLLMProvider
from src.llm.provider import AzureOpenAIProvider, OpenAICompatibleProvider, get_llm_provider

ENV_NAMES = ['LLM_PROVIDER', 'LLM_API_KEY', 'LLM_BASE_URL', 'LLM_MODEL', 'LLM_EMBEDDING_MODEL', 'OPENAI_API_KEY', 'OPENAI_API_BASE', 'OPENAI_CHAT_MODEL', 'OPENAI_EMBEDDING_MODEL', 'AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'USE_MOCK_LLM']

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

def make_settings(**env) -> Settings:
    return Settings(_env_file=None, **env)

def test_no_keys_falls_back_to_mock():
    assert isinstance(get_llm_provider(make_settings()), MockLLMProvider)

def test_generic_key_uses_openai_compatible_client(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'dummy-key')
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:9/v1')
    monkeypatch.setenv('LLM_MODEL', 'my-model')
    settings = make_settings()
    provider = get_llm_provider(settings)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert str(provider.client.base_url).rstrip('/') == 'http://127.0.0.1:9/v1'
    assert settings.llm_model == 'my-model'

def test_openai_compatible_provider_name(monkeypatch):
    monkeypatch.setenv('LLM_PROVIDER', 'openai_compatible')
    monkeypatch.setenv('LLM_API_KEY', 'dummy-key')
    settings = make_settings()
    assert settings.llm_provider == 'openai'
    assert isinstance(get_llm_provider(settings), OpenAICompatibleProvider)

def test_old_openai_names_still_work(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'dummy-key')
    monkeypatch.setenv('OPENAI_API_BASE', 'http://127.0.0.1:9/v1')
    settings = make_settings()
    assert settings.llm_api_key == 'dummy-key'
    assert settings.llm_base_url == 'http://127.0.0.1:9/v1'

def test_empty_values_use_defaults(monkeypatch):
    monkeypatch.setenv('LLM_BASE_URL', '')
    monkeypatch.setenv('LLM_MODEL', '')
    settings = make_settings()
    assert settings.llm_base_url == 'https://api.openai.com/v1'
    assert settings.llm_model == 'gpt-4o'

def test_azure_optional(monkeypatch):
    monkeypatch.setenv('LLM_PROVIDER', 'azure')
    monkeypatch.setenv('AZURE_OPENAI_API_KEY', 'dummy-key')
    monkeypatch.setenv('AZURE_OPENAI_ENDPOINT', 'https://example.openai.azure.com/')
    assert isinstance(get_llm_provider(make_settings()), AzureOpenAIProvider)

def test_azure_provider_without_azure_keys_falls_back_to_mock(monkeypatch):
    monkeypatch.setenv('LLM_PROVIDER', 'azure')
    assert isinstance(get_llm_provider(make_settings()), MockLLMProvider)
