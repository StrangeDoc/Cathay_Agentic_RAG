from pathlib import Path
from typing import Any, Literal
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')
    llm_provider: str = Field(default='openai', description='Primary LLM provider to use')
    azure_openai_api_key: str = Field(default='', description='Azure OpenAI API key')
    azure_openai_endpoint: str = Field(default='', description='Azure OpenAI endpoint URL')
    azure_openai_api_version: str = Field(default='2024-02-01', description='API version')
    azure_openai_chat_deployment: str = Field(default='gpt-4o', description='Chat model deployment name')
    azure_openai_embedding_deployment: str = Field(default='text-embedding-3-small', description='Embedding model deployment name')
    llm_api_key: str = Field(default='', validation_alias=AliasChoices('llm_api_key', 'LLM_API_KEY', 'OPENAI_API_KEY'), description='OpenAI-compatible API key')
    llm_base_url: str = Field(default='https://api.openai.com/v1', validation_alias=AliasChoices('llm_base_url', 'LLM_BASE_URL', 'OPENAI_API_BASE'), description='OpenAI-compatible API base URL')
    llm_model: str = Field(default='gpt-4o', validation_alias=AliasChoices('llm_model', 'LLM_MODEL', 'OPENAI_CHAT_MODEL'), description='Chat model name')
    llm_embedding_model: str = Field(default='text-embedding-3-small', validation_alias=AliasChoices('llm_embedding_model', 'LLM_EMBEDDING_MODEL', 'OPENAI_EMBEDDING_MODEL'), description='Embedding model name')
    embedding_provider: Literal['local', 'azure'] = Field(default='local', description='Embedding backend: local sentence-transformers or Azure OpenAI')
    local_embedding_model: str = Field(default='BAAI/bge-small-zh-v1.5', description='Hugging Face sentence-transformers model for local embeddings')
    retrieval_top_k: int = Field(default=8, description='Chunks returned by each retrieval tool call')
    retrieval_candidate_k: int = Field(default=20, description='Candidates fetched from BM25 and from vector search before RRF fusion')
    retrieval_final_k: int = Field(default=10, description='Maximum unique chunks passed to the answer prompt')
    retrieval_rerank_top_k: int = Field(default=5, description='Chunks after reranking')
    retrieval_vector_weight: float = Field(default=0.6, description='Weight for vector search')
    retrieval_bm25_weight: float = Field(default=0.4, description='Weight for BM25 search')
    agent_max_iterations: int = Field(default=10, description='Max agent loop iterations')
    agent_temperature: float = Field(default=0.1, description='LLM temperature')
    data_dir: Path = Field(default=Path('data'), description='Data directory')
    vector_store_dir: Path = Field(default=Path('data/vectorstore'), description='Vector store')
    bm25_index_path: Path = Field(default=Path('data/bm25_index.pkl'), description='BM25 index')
    log_level: str = Field(default='INFO', description='Logging level')
    use_mock_llm: bool = Field(default=False, description='Use mock LLM for testing')

    @field_validator('llm_provider', mode='before')
    @classmethod
    def normalize_llm_provider(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower().replace('-', '_')
            if value in ('openai_compatible', 'openai_compat', 'generic', ''):
                return 'openai'
        return value

    @field_validator('llm_base_url', mode='before')
    @classmethod
    def default_base_url(cls, value: Any) -> Any:
        return value or 'https://api.openai.com/v1'

    @field_validator('llm_model', mode='before')
    @classmethod
    def default_model(cls, value: Any) -> Any:
        return value or 'gpt-4o'

    @field_validator('llm_embedding_model', mode='before')
    @classmethod
    def default_embedding_model(cls, value: Any) -> Any:
        return value or 'text-embedding-3-small'

    @property
    def pdf_path(self) -> Path:
        return self.data_dir / '海外旅行不便險條款-2.pdf'

    def has_azure_config(self) -> bool:
        return bool(self.azure_openai_api_key and self.azure_openai_endpoint)

    def has_openai_config(self) -> bool:
        return bool(self.llm_api_key)

def get_settings() -> Settings:
    return Settings()
settings = get_settings()
