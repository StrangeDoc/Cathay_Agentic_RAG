"""Configuration management for the Agentic RAG Chatbot.

All configuration is loaded from environment variables or .env file.
See .env.example for available options.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider
    llm_provider: Literal["azure", "openai"] = Field(
        default="azure",
        description="Primary LLM provider to use",
    )

    # Azure OpenAI
    azure_openai_api_key: str = Field(default="", description="Azure OpenAI API key")
    azure_openai_endpoint: str = Field(default="", description="Azure OpenAI endpoint URL")
    azure_openai_api_version: str = Field(default="2024-02-01", description="API version")
    azure_openai_chat_deployment: str = Field(
        default="gpt-4o", description="Chat model deployment name"
    )
    azure_openai_embedding_deployment: str = Field(
        default="text-embedding-3-small", description="Embedding model deployment name"
    )

    # OpenAI-compatible fallback
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_api_base: str = Field(
        default="https://api.openai.com/v1", description="OpenAI-compatible API base URL"
    )
    openai_chat_model: str = Field(default="gpt-4o", description="Chat model name")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", description="Embedding model name"
    )

    # Retrieval settings
    retrieval_top_k: int = Field(default=10, description="Number of chunks to retrieve")
    retrieval_rerank_top_k: int = Field(default=5, description="Chunks after reranking")
    retrieval_vector_weight: float = Field(default=0.6, description="Weight for vector search")
    retrieval_bm25_weight: float = Field(default=0.4, description="Weight for BM25 search")

    # Agent settings
    agent_max_iterations: int = Field(default=10, description="Max agent loop iterations")
    agent_temperature: float = Field(default=0.1, description="LLM temperature")

    # Paths
    data_dir: Path = Field(default=Path("data"), description="Data directory")
    vector_store_dir: Path = Field(default=Path("data/vectorstore"), description="Vector store")
    bm25_index_path: Path = Field(default=Path("data/bm25_index.pkl"), description="BM25 index")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    # Development
    use_mock_llm: bool = Field(default=False, description="Use mock LLM for testing")

    @property
    def pdf_path(self) -> Path:
        """Path to the insurance policy PDF."""
        return self.data_dir / "海外旅行不便險條款-2.pdf"

    def has_azure_config(self) -> bool:
        """Check if Azure OpenAI is configured."""
        return bool(self.azure_openai_api_key and self.azure_openai_endpoint)

    def has_openai_config(self) -> bool:
        """Check if OpenAI-compatible API is configured."""
        return bool(self.openai_api_key)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()


# Convenience export
settings = get_settings()
