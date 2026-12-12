"""BM25 retrieval with Chinese tokenization.

Design Decision:
- Uses jieba for Chinese word segmentation
- Handles mixed Chinese/English text
- Provides metadata filtering support
- BM25 is effective for exact term matching (e.g., article numbers, specific terms)
"""

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from src.ingestion import Chunk
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class BM25Result:
    """BM25 search result."""

    chunk: Chunk
    score: float


class BM25Retriever:
    """BM25 retriever with Chinese tokenization.

    Design Decisions:
    - jieba segmentation for Chinese text
    - Preserves special patterns (article numbers, Chinese numerals)
    - Supports metadata filtering (coverage type, exclusions)
    - Saves/loads index for fast startup
    """

    def __init__(self, chunks: list[Chunk] | None = None):
        """Initialize BM25 retriever.

        Args:
            chunks: List of document chunks. If None, call index() later.
        """
        self.chunks: list[Chunk] = chunks or []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None

        if self.chunks:
            self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text using jieba with special handling.

        Args:
            text: Input text (Chinese/English mixed)

        Returns:
            List of tokens
        """
        # Preserve article numbers as single tokens (e.g., "第三十條")
        article_pattern = re.compile(r"第[一二三四五六七八九十百]+條")
        articles = article_pattern.findall(text)

        # Use jieba for segmentation
        tokens = list(jieba.cut(text))

        # Filter out short tokens and whitespace
        tokens = [t.strip() for t in tokens if len(t.strip()) > 0]

        # Add preserved article numbers back as single tokens
        for article in articles:
            if article not in tokens:
                tokens.append(article)

        return tokens

    def _build_index(self) -> None:
        """Build BM25 index from chunks."""
        logger.info("building_bm25_index", chunk_count=len(self.chunks))

        self.tokenized_corpus = [
            self._tokenize(chunk.content) for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        logger.info(
            "bm25_index_built",
            vocab_size=len(set(t for doc in self.tokenized_corpus for t in doc)),
        )

    def index(self, chunks: list[Chunk]) -> None:
        """Index chunks for retrieval.

        Args:
            chunks: List of document chunks
        """
        self.chunks = chunks
        self._build_index()

    def search(
        self,
        query: str,
        top_k: int = 10,
        coverage_filter: str | None = None,
        exclusions_only: bool = False,
        claim_docs_only: bool = False,
    ) -> list[BM25Result]:
        """Search for relevant chunks.

        Args:
            query: Search query
            top_k: Number of results to return
            coverage_filter: Filter by coverage type (e.g., "班機延誤")
            exclusions_only: Only return exclusion clauses
            claim_docs_only: Only return claim document clauses

        Returns:
            List of BM25Result objects sorted by score
        """
        if not self.bm25 or not self.chunks:
            logger.warning("bm25_index_not_built")
            return []

        # Tokenize query
        query_tokens = self._tokenize(query)
        logger.debug("bm25_query_tokens", tokens=query_tokens[:10])

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Create results with filtering
        results: list[BM25Result] = []
        for idx, score in enumerate(scores):
            chunk = self.chunks[idx]

            # Apply filters
            if coverage_filter and chunk.coverage_type != coverage_filter:
                continue
            if exclusions_only and not chunk.is_exclusion:
                continue
            if claim_docs_only and not chunk.is_claim_doc:
                continue

            results.append(BM25Result(chunk=chunk, score=float(score)))

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)

        return results[:top_k]

    def save(self, path: Path | str) -> None:
        """Save index to file.

        Args:
            path: Path to save index
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "chunks": [c.to_dict() for c in self.chunks],
            "tokenized_corpus": self.tokenized_corpus,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

        logger.info("bm25_index_saved", path=str(path))

    def load(self, path: Path | str) -> None:
        """Load index from file.

        Args:
            path: Path to load index from

        Raises:
            FileNotFoundError: If index file doesn't exist
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")

        with open(path, "rb") as f:
            data = pickle.load(f)

        self.chunks = [Chunk.from_dict(c) for c in data["chunks"]]
        self.tokenized_corpus = data["tokenized_corpus"]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        logger.info("bm25_index_loaded", path=str(path), chunk_count=len(self.chunks))
