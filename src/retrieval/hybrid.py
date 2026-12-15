from dataclasses import dataclass
from src.config import Settings, get_settings
from src.ingestion import Chunk
from src.llm import LLMProvider
from src.utils import get_logger
from .bm25 import BM25Retriever
from .vector_store import VectorStoreRetriever
logger = get_logger(__name__)

@dataclass
class HybridResult:
    chunk: Chunk
    combined_score: float
    bm25_score: float
    vector_score: float
    bm25_rank: int
    vector_rank: int

class HybridRetriever:

    def __init__(self, llm_provider: LLMProvider, chunks: list[Chunk] | None=None, settings: Settings | None=None):
        self.settings = settings or get_settings()
        self.llm_provider = llm_provider
        self.bm25 = BM25Retriever()
        self.vector = VectorStoreRetriever(llm_provider=llm_provider, persist_dir=self.settings.vector_store_dir)
        if chunks:
            self.index(chunks)
        logger.info('initialized_hybrid_retriever', vector_weight=self.settings.retrieval_vector_weight, bm25_weight=self.settings.retrieval_bm25_weight)

    def index(self, chunks: list[Chunk]) -> None:
        logger.info('indexing_hybrid', chunk_count=len(chunks))
        self.bm25.index(chunks)
        self.vector.index(chunks)

    def search(self, query: str, top_k: int | None=None, coverage_filter: str | None=None, exclusions_only: bool=False, claim_docs_only: bool=False, rrf_k: int=60) -> list[HybridResult]:
        top_k = top_k or self.settings.retrieval_top_k
        fetch_k = max(self.settings.retrieval_candidate_k, top_k)
        bm25_results = self.bm25.search(query=query, top_k=fetch_k, coverage_filter=coverage_filter, exclusions_only=exclusions_only, claim_docs_only=claim_docs_only)
        vector_results = self.vector.search(query=query, top_k=fetch_k, coverage_filter=coverage_filter, exclusions_only=exclusions_only, claim_docs_only=claim_docs_only)
        logger.debug('hybrid_search_candidates', bm25_count=len(bm25_results), vector_count=len(vector_results))
        bm25_ranks: dict[str, tuple[int, float]] = {}
        for rank, result in enumerate(bm25_results, start=1):
            bm25_ranks[result.chunk.chunk_id] = (rank, result.score)
        vector_ranks: dict[str, tuple[int, float]] = {}
        for rank, result in enumerate(vector_results, start=1):
            vector_ranks[result.chunk.chunk_id] = (rank, result.score)
        all_chunk_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())
        hybrid_results: list[HybridResult] = []
        bm25_weight = self.settings.retrieval_bm25_weight
        vector_weight = self.settings.retrieval_vector_weight
        for chunk_id in all_chunk_ids:
            bm25_rank, bm25_score = bm25_ranks.get(chunk_id, (len(bm25_results) + 1, 0.0))
            vector_rank, vector_score = vector_ranks.get(chunk_id, (len(vector_results) + 1, 0.0))
            rrf_bm25 = 1.0 / (rrf_k + bm25_rank)
            rrf_vector = 1.0 / (rrf_k + vector_rank)
            combined_score = bm25_weight * rrf_bm25 + vector_weight * rrf_vector
            chunk = None
            for result in bm25_results:
                if result.chunk.chunk_id == chunk_id:
                    chunk = result.chunk
                    break
            if chunk is None:
                for result in vector_results:
                    if result.chunk.chunk_id == chunk_id:
                        chunk = result.chunk
                        break
            if chunk:
                hybrid_results.append(HybridResult(chunk=chunk, combined_score=combined_score, bm25_score=bm25_score, vector_score=vector_score, bm25_rank=bm25_rank, vector_rank=vector_rank))
        hybrid_results.sort(key=lambda r: r.combined_score, reverse=True)
        return hybrid_results[:top_k]

    def search_with_rerank(self, query: str, top_k: int | None=None, rerank_top_k: int | None=None, coverage_filter: str | None=None, exclusions_only: bool=False, claim_docs_only: bool=False) -> list[HybridResult]:
        rerank_top_k = rerank_top_k or self.settings.retrieval_rerank_top_k
        results = self.search(query=query, top_k=top_k, coverage_filter=coverage_filter, exclusions_only=exclusions_only, claim_docs_only=claim_docs_only)
        return results[:rerank_top_k]

    def get_chunk_by_article(self, article_number: int) -> Chunk | None:
        for chunk in self.bm25.chunks:
            if chunk.article_number == article_number:
                return chunk
        for chunk in self.vector.chunks:
            if chunk.article_number == article_number:
                return chunk
        return None

    @property
    def is_ready(self) -> bool:
        return bool(self.bm25.chunks) and bool(self.vector.chunks)

    def save_bm25_index(self) -> None:
        self.bm25.save(self.settings.bm25_index_path)

    def load_bm25_index(self) -> None:
        self.bm25.load(self.settings.bm25_index_path)
