"""LLM provider abstraction supporting Azure OpenAI and OpenAI-compatible APIs.

Design Decision:
- Azure OpenAI is the primary provider (candidate's workplace requirement)
- OpenAI-compatible API serves as fallback (works with OpenAI, Ollama, LM Studio, etc.)
- Both share the same interface for seamless switching
"""

from abc import ABC, abstractmethod
from typing import Any

from openai import AzureOpenAI, OpenAI

from src.config import Settings, get_settings
from src.utils import get_logger

logger = get_logger(__name__)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        **kwargs: Any,
    ) -> str:
        """Generate a chat completion.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens in response

        Returns:
            Generated text response
        """
        pass

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        pass


class AzureOpenAIProvider(LLMProvider):
    """Azure OpenAI provider implementation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )
        logger.info(
            "initialized_azure_openai",
            endpoint=settings.azure_openai_endpoint,
            chat_deployment=settings.azure_openai_chat_deployment,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        **kwargs: Any,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.azure_openai_chat_deployment,
            messages=messages,  # type: ignore
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.settings.azure_openai_embedding_deployment,
            input=texts,
        )
        return [item.embedding for item in response.data]


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible API provider (works with OpenAI, Ollama, LM Studio, etc.)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
        )
        logger.info(
            "initialized_openai_compatible",
            base_url=settings.openai_api_base,
            chat_model=settings.openai_chat_model,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2000,
        **kwargs: Any,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.openai_chat_model,
            messages=messages,  # type: ignore
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.settings.openai_embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Factory function to get the appropriate LLM provider.

    Provider selection priority:
    1. If USE_MOCK_LLM=true, return MockLLMProvider
    2. If LLM_PROVIDER=azure and Azure is configured, use AzureOpenAI
    3. If LLM_PROVIDER=openai and OpenAI is configured, use OpenAI-compatible
    4. Fall back to whichever is configured

    Args:
        settings: Optional settings override

    Returns:
        Configured LLMProvider instance

    Raises:
        ValueError: If no provider is properly configured
    """
    if settings is None:
        settings = get_settings()

    # Check for mock mode (testing)
    if settings.use_mock_llm:
        from .mock import MockLLMProvider

        logger.info("using_mock_llm_provider")
        return MockLLMProvider()

    # Try configured provider first
    if settings.llm_provider == "azure" and settings.has_azure_config():
        return AzureOpenAIProvider(settings)

    if settings.llm_provider == "openai" and settings.has_openai_config():
        return OpenAICompatibleProvider(settings)

    # Fallback: try any available provider
    if settings.has_azure_config():
        logger.warning("falling_back_to_azure", reason="configured provider unavailable")
        return AzureOpenAIProvider(settings)

    if settings.has_openai_config():
        logger.warning("falling_back_to_openai", reason="configured provider unavailable")
        return OpenAICompatibleProvider(settings)

    raise ValueError(
        "No LLM provider configured. Please set either Azure OpenAI or OpenAI credentials "
        "in your .env file. See .env.example for details."
    )
