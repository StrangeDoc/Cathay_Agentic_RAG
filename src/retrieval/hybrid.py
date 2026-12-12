"""Hybrid retrieval combining BM25 and vector search.

Design Decision:
- Combines lexical (BM25) and semantic (vector) search
- Reciprocal Rank Fusion (RRF) for score combination
- Configurable weights for different use cases
- BM25 excels at exact matches; vector excels at semantic similarity
"""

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
    """Hybrid search result with combined scoring."""

    chunk: Chunk
    combined_score: float
    bm25_score: float
    vector_score: float
    bm25_rank: int
    vector_rank: int


class HybridRetriever:
    """Hybrid retriever combining BM25 and vector search.

    Design Decisions:
    - Reciprocal Rank Fusion (RRF) for combining rankings
    - Configurable weights for BM25 vs vector
    - Fetches more candidates than final top_k for better fusion
    - Supports metadata filtering on both retrievers
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        chunks: list[Chunk] | None = None,
        settings: Settings | None = None,
    ):
        """Initialize hybrid retriever.

        Args:
            llm_provider: LLM provider for embeddings
            chunks: Document chunks to index
            settings: Configuration settings
        """
        self.settings = settings or get_settings()
        self.llm_provider = llm_provider

        # Initialize retrievers
        self.bm25 = BM25Retriever()
        self.vector = VectorStoreRetriever(
            llm_provider=llm_provider,
            persist_dir=self.settings.vector_store_dir,
        )

        # Index if chunks provided
        if chunks:
            self.index(chunks)

        logger.info(
            "initialized_hybrid_retriever",
            vector_weight=self.settings.retrieval_vector_weight,
            bm25_weight=self.settings.retrieval_bm25_weight,
        )

    def index(self, chunks: list[Chunk]) -> None:
        """Index chunks in both retrievers.

        Args:
            chunks: Document chunks to index
        """
        logger.info("indexing_hybrid", chunk_count=len(chunks))
        self.bm25.index(chunks)
        self.vector.index(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        coverage_filter: str | None = None,
        exclusions_only: bool = False,
        claim_docs_only: bool = False,
        rrf_k: int = 60,
    ) -> list[HybridResult]:
        """Search using hybrid retrieval.

        Args:
            query: Search query
            top_k: Number of results (defaults to settings.retrieval_top_k)
            coverage_filter: Filter by coverage type
            exclusions_only: Only return exclusion clauses
            claim_docs_only: Only return claim document clauses
            rrf_k: RRF constant (higher = less weight to rank position)

        Returns:
            List of HybridResult objects with combined scores
        """
        top_k = top_k or self.settings.retrieval_top_k
        # Fetch more candidates for better fusion
        fetch_k = min(top_k * 3, 50)

        # Search both retrievers
        bm25_results = self.bm25.search(
            query=query,
            top_k=fetch_k,
            coverage_filter=coverage_filter,
            exclusions_only=exclusions_only,
            claim_docs_only=claim_docs_only,
        )
        vector_results = self.vector.search(
            query=query,
            top_k=fetch_k,
            coverage_filter=coverage_filter,
            exclusions_only=exclusions_only,
            claim_docs_only=claim_docs_only,
        )

        logger.debug(
            "hybrid_search_candidates",
            bm25_count=len(bm25_results),
            vector_count=len(vector_results),
        )

        # Build rank maps
        bm25_ranks: dict[str, tuple[int, float]] = {}
        for rank, result in enumerate(bm25_results, start=1):
            bm25_ranks[result.chunk.chunk_id] = (rank, result.score)

        vector_ranks: dict[str, tuple[int, float]] = {}
        for rank, result in enumerate(vector_results, start=1):
            vector_ranks[result.chunk.chunk_id] = (rank, result.score)

        # Collect all unique chunk IDs
        all_chunk_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())

        # Calculate RRF scores
        hybrid_results: list[HybridResult] = []
        bm25_weight = self.settings.retrieval_bm25_weight
        vector_weight = self.settings.retrieval_vector_weight

        for chunk_id in all_chunk_ids:
            bm25_rank, bm25_score = bm25_ranks.get(chunk_id, (len(bm25_results) + 1, 0.0))
            vector_rank, vector_score = vector_ranks.get(
                chunk_id, (len(vector_results) + 1, 0.0)
            )

            # RRF score calculation
            rrf_bm25 = 1.0 / (rrf_k + bm25_rank)
            rrf_vector = 1.0 / (rrf_k + vector_rank)

            combined_score = (bm25_weight * rrf_bm25) + (vector_weight * rrf_vector)

            # Get the chunk from either retriever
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
                hybrid_results.append(
                    HybridResult(
                        chunk=chunk,
                        combined_score=combined_score,
                        bm25_score=bm25_score,
                        vector_score=vector_score,
                        bm25_rank=bm25_rank,
                        vector_rank=vector_rank,
                    )
                )

        # Sort by combined score
        hybrid_results.sort(key=lambda r: r.combined_score, reverse=True)

        return hybrid_results[:top_k]

    def search_with_rerank(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        coverage_filter: str | None = None,
        exclusions_only: bool = False,
        claim_docs_only: bool = False,
    ) -> list[HybridResult]:
        """Search with optional reranking step.

        TODO: Implement reranking with a cross-encoder or Cohere rerank API.
        Currently just returns hybrid results.

        Args:
            query: Search query
            top_k: Initial retrieval count
            rerank_top_k: Final count after reranking
            coverage_filter: Filter by coverage type
            exclusions_only: Only return exclusion clauses
            claim_docs_only: Only return claim document clauses

        Returns:
            List of HybridResult objects
        """
        rerank_top_k = rerank_top_k or self.settings.retrieval_rerank_top_k

        # Get initial results
        results = self.search(
            query=query,
            top_k=top_k,
            coverage_filter=coverage_filter,
            exclusions_only=exclusions_only,
            claim_docs_only=claim_docs_only,
        )

        # TODO: Add reranking step here
        # Options:
        # 1. Cross-encoder reranking (e.g., ms-marco-MiniLM)
        # 2. Cohere Rerank API
        # 3. LLM-based reranking

        return results[:rerank_top_k]

    def get_chunk_by_article(self, article_number: int) -> Chunk | None:
        """Get chunk by article number.

        Args:
            article_number: Article number (條號)

        Returns:
            Chunk if found, None otherwise
        """
        chunk_id = f"article_{article_number}"
        return self.vector.get_chunk_by_id(chunk_id)

    def save_bm25_index(self) -> None:
        """Save BM25 index to configured path."""
        self.bm25.save(self.settings.bm25_index_path)

    def load_bm25_index(self) -> None:
        """Load BM25 index from configured path."""
        self.bm25.load(self.settings.bm25_index_path)
