from abc import ABC, abstractmethod
from typing import Any
from openai import AzureOpenAI, OpenAI
from src.config import Settings, get_settings
from src.utils import get_logger
logger = get_logger(__name__)
_local_embedder = None
_local_embedder_name: str | None = None
BGE_ZH_QUERY_INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'

def local_sentence_embeddings(texts: list[str], model_name: str, is_query: bool=False) -> list[list[float]]:
    global _local_embedder, _local_embedder_name
    if _local_embedder is None or _local_embedder_name != model_name:
        from sentence_transformers import SentenceTransformer
        logger.info('loading_local_embedding_model', model=model_name)
        _local_embedder = SentenceTransformer(model_name)
        _local_embedder_name = model_name
        logger.info('loaded_local_embedding_model', model=model_name)
    encode_texts = texts
    model_lower = model_name.lower()
    if is_query and 'bge' in model_lower and ('zh' in model_lower):
        encode_texts = [BGE_ZH_QUERY_INSTRUCTION + t for t in texts]
    vectors = _local_embedder.encode(encode_texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]

def embed_texts(texts: list[str], settings: Settings, is_query: bool=False) -> list[list[float]]:
    if settings.embedding_provider == 'local':
        return local_sentence_embeddings(texts, settings.local_embedding_model, is_query=is_query)
    if settings.embedding_provider == 'azure':
        client = AzureOpenAI(api_key=settings.azure_openai_api_key, api_version=settings.azure_openai_api_version, azure_endpoint=settings.azure_openai_endpoint)
        response = client.embeddings.create(model=settings.azure_openai_embedding_deployment, input=texts)
        return [item.embedding for item in response.data]
    raise ValueError(f'Unknown embedding provider: {settings.embedding_provider}')

def embedding_id(settings: Settings) -> str:
    if settings.embedding_provider == 'local':
        return f'local:{settings.local_embedding_model}'
    return f'azure:{settings.azure_openai_embedding_deployment}'

class LLMProvider(ABC):

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], temperature: float=0.1, max_tokens: int=2000, **kwargs: Any) -> str:
        pass

    @abstractmethod
    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        pass

class AzureOpenAIProvider(LLMProvider):

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AzureOpenAI(api_key=settings.azure_openai_api_key, api_version=settings.azure_openai_api_version, azure_endpoint=settings.azure_openai_endpoint)
        logger.info('initialized_azure_openai', endpoint=settings.azure_openai_endpoint, chat_deployment=settings.azure_openai_chat_deployment)

    def chat(self, messages: list[dict[str, str]], temperature: float=0.1, max_tokens: int=2000, **kwargs: Any) -> str:
        response = self.client.chat.completions.create(model=self.settings.azure_openai_chat_deployment, messages=messages, temperature=temperature, max_tokens=max_tokens, **kwargs)
        return response.choices[0].message.content or ''

    @property
    def embedding_id(self) -> str:
        return embedding_id(self.settings)

    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return embed_texts(texts, self.settings, is_query=bool(kwargs.get('is_query')))

class OpenAICompatibleProvider(LLMProvider):

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_api_base)
        logger.info('initialized_openai_compatible', base_url=settings.openai_api_base, chat_model=settings.openai_chat_model)

    def chat(self, messages: list[dict[str, str]], temperature: float=0.1, max_tokens: int=2000, **kwargs: Any) -> str:
        response = self.client.chat.completions.create(model=self.settings.openai_chat_model, messages=messages, temperature=temperature, max_tokens=max_tokens, **kwargs)
        return response.choices[0].message.content or ''

    @property
    def embedding_id(self) -> str:
        if self.settings.embedding_provider == 'local':
            return embedding_id(self.settings)
        return f'openai:{self.settings.openai_embedding_model}'

    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if self.settings.embedding_provider == 'local':
            return embed_texts(texts, self.settings, is_query=bool(kwargs.get('is_query')))
        response = self.client.embeddings.create(model=self.settings.openai_embedding_model, input=texts)
        return [item.embedding for item in response.data]

def get_llm_provider(settings: Settings | None=None) -> LLMProvider:
    if settings is None:
        settings = get_settings()
    if settings.use_mock_llm:
        from .mock import MockLLMProvider
        logger.info('using_mock_llm_provider')
        return MockLLMProvider()
    if settings.llm_provider == 'azure' and settings.has_azure_config():
        return AzureOpenAIProvider(settings)
    if settings.llm_provider == 'openai' and settings.has_openai_config():
        return OpenAICompatibleProvider(settings)
    if settings.has_azure_config():
        logger.warning('falling_back_to_azure', reason='configured provider unavailable')
        return AzureOpenAIProvider(settings)
    if settings.has_openai_config():
        logger.warning('falling_back_to_openai', reason='configured provider unavailable')
        return OpenAICompatibleProvider(settings)
    raise ValueError('No LLM provider configured. Please set either Azure OpenAI or OpenAI credentials in your .env file. See .env.example for details.')
