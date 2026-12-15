from __future__ import annotations
import pickle
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from src.ingestion import Chunk
from src.ingestion.chunker import matches_coverage
from src.llm import LLMProvider
from src.utils import get_logger
logger = get_logger(__name__)

@dataclass
class VectorResult:
    chunk: Chunk
    score: float
    distance: float

class VectorStoreRetriever:
    INDEX_FILENAME = 'numpy_index.pkl'

    def __init__(self, llm_provider: LLMProvider, persist_dir: Path | str | None=None):
        self.llm_provider = llm_provider
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self._id_to_index: dict[str, int] = {}
        if self.persist_dir:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._load()
        logger.info('initialized_vector_store', persist_dir=str(self.persist_dir) if self.persist_dir else 'in-memory', backend='numpy', chunk_count=len(self.chunks))

    @property
    def embedding_id(self) -> str:
        return str(getattr(self.llm_provider, 'embedding_id', type(self.llm_provider).__name__))

    @property
    def _index_path(self) -> Path | None:
        if not self.persist_dir:
            return None
        return self.persist_dir / self.INDEX_FILENAME

    def _load(self) -> None:
        path = self._index_path
        if not path or not path.exists():
            return
        with path.open('rb') as f:
            data = pickle.load(f)
        if data.get('embedding_id') != self.embedding_id:
            logger.warning('vector_index_embedding_mismatch', stored=data.get('embedding_id'), current=self.embedding_id)
            return
        self.chunks = data['chunks']
        self.embeddings = data['embeddings']
        self._id_to_index = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        logger.info('loaded_numpy_vector_index', count=len(self.chunks))

    def _save(self) -> None:
        path = self._index_path
        if not path:
            return
        with path.open('wb') as f:
            pickle.dump({'chunks': self.chunks, 'embeddings': self.embeddings, 'embedding_id': self.embedding_id}, f)

    def index(self, chunks: list[Chunk], batch_size: int=100) -> None:
        self.chunks = list(chunks)
        self._id_to_index = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        logger.info('indexing_chunks', count=len(chunks))
        all_embeddings: list[list[float]] = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.content for c in batch]
            all_embeddings.extend(self.llm_provider.embed(texts))
            logger.debug('indexed_batch', start=i, end=i + len(batch))
        matrix = np.asarray(all_embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        self.embeddings = matrix / norms
        self._save()
        logger.info('indexing_complete', total=len(chunks))

    def search(self, query: str, top_k: int=10, coverage_filter: str | None=None, exclusions_only: bool=False, claim_docs_only: bool=False) -> list[VectorResult]:
        if not self.chunks or self.embeddings is None:
            self._load()
        if not self.chunks or self.embeddings is None:
            return []
        candidates = list(range(len(self.chunks)))
        if coverage_filter:
            candidates = [i for i in candidates if matches_coverage(self.chunks[i], coverage_filter, by_article=exclusions_only or claim_docs_only)]
        if exclusions_only:
            candidates = [i for i in candidates if self.chunks[i].is_exclusion]
        if claim_docs_only:
            candidates = [i for i in candidates if self.chunks[i].is_claim_doc]
        if not candidates:
            return []
        query_embedding = np.asarray(self.llm_provider.embed([query], is_query=True)[0], dtype=np.float32)
        query_norm = np.linalg.norm(query_embedding)
        if query_norm > 0:
            query_embedding = query_embedding / query_norm
        candidate_matrix = self.embeddings[candidates]
        similarities = candidate_matrix @ query_embedding
        order = np.argsort(-similarities)[:top_k]
        results: list[VectorResult] = []
        for rank in order:
            idx = candidates[int(rank)]
            score = float(similarities[rank])
            results.append(VectorResult(chunk=self.chunks[idx], score=score, distance=1.0 - score))
        return results

    def get_chunk_by_id(self, chunk_id: str) -> Chunk | None:
        if not self.chunks:
            self._load()
        idx = self._id_to_index.get(chunk_id)
        if idx is None:
            return None
        return self.chunks[idx]
