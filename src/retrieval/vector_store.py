"""Vector store retrieval using ChromaDB.

Design Decision:
- ChromaDB for local vector storage (no external dependencies)
- Supports metadata filtering for coverage type, exclusions
- Lazy embedding - only embeds on first query or explicit call
- Persistent storage for fast startup
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.ingestion import Chunk
from src.llm import LLMProvider
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class VectorResult:
    """Vector search result."""

    chunk: Chunk
    score: float  # Similarity score (higher = more similar)
    distance: float  # Raw distance from ChromaDB


class VectorStoreRetriever:
    """Vector store retriever using ChromaDB.

    Design Decisions:
    - Uses ChromaDB for local persistent storage
    - Embeddings via LLMProvider (Azure OpenAI or OpenAI-compatible)
    - Metadata filtering for coverage type and clause type
    - Batch embedding for efficiency
    """

    COLLECTION_NAME = "insurance_chunks"

    def __init__(
        self,
        llm_provider: LLMProvider,
        persist_dir: Path | str | None = None,
    ):
        """Initialize vector store.

        Args:
            llm_provider: LLM provider for embeddings
            persist_dir: Directory for persistent storage. If None, uses in-memory.
        """
        self.llm_provider = llm_provider
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.chunks: list[Chunk] = []

        # Initialize ChromaDB
        if self.persist_dir:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self.client = chromadb.Client(
                settings=ChromaSettings(anonymized_telemetry=False)
            )

        self._collection: chromadb.Collection | None = None
        logger.info(
            "initialized_vector_store",
            persist_dir=str(self.persist_dir) if self.persist_dir else "in-memory",
        )

    @property
    def collection(self) -> chromadb.Collection:
        """Get or create the collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def index(self, chunks: list[Chunk], batch_size: int = 100) -> None:
        """Index chunks into vector store.

        Args:
            chunks: List of document chunks
            batch_size: Number of chunks to embed at once
        """
        self.chunks = chunks
        logger.info("indexing_chunks", count=len(chunks))

        # Clear existing collection if it exists
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass  # Collection doesn't exist yet, which is fine
        self._collection = None

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._index_batch(batch)
            logger.debug("indexed_batch", start=i, end=i + len(batch))

        logger.info("indexing_complete", total=len(chunks))

    def _index_batch(self, chunks: list[Chunk]) -> None:
        """Index a batch of chunks."""
        texts = [c.content for c in chunks]
        embeddings = self.llm_provider.embed(texts)

        # Prepare metadata
        metadatas: list[dict[str, Any]] = []
        for chunk in chunks:
            metadatas.append({
                "article_number": chunk.article_number or 0,
                "article_title": chunk.article_title,
                "chapter": chunk.chapter,
                "chapter_number": chunk.chapter_number or 0,
                "coverage_type": chunk.coverage_type,
                "is_exclusion": chunk.is_exclusion,
                "is_claim_doc": chunk.is_claim_doc,
                "pages": ",".join(str(p) for p in chunk.pages),
            })

        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        coverage_filter: str | None = None,
        exclusions_only: bool = False,
        claim_docs_only: bool = False,
    ) -> list[VectorResult]:
        """Search for relevant chunks.

        Args:
            query: Search query
            top_k: Number of results to return
            coverage_filter: Filter by coverage type
            exclusions_only: Only return exclusion clauses
            claim_docs_only: Only return claim document clauses

        Returns:
            List of VectorResult objects sorted by similarity
        """
        # Build where clause for filtering
        where_clause: dict[str, Any] | None = None
        conditions: list[dict[str, Any]] = []

        if coverage_filter:
            conditions.append({"coverage_type": {"$eq": coverage_filter}})
        if exclusions_only:
            conditions.append({"is_exclusion": {"$eq": True}})
        if claim_docs_only:
            conditions.append({"is_claim_doc": {"$eq": True}})

        if len(conditions) == 1:
            where_clause = conditions[0]
        elif len(conditions) > 1:
            where_clause = {"$and": conditions}

        # Embed query
        query_embedding = self.llm_provider.embed([query])[0]

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        # Convert to VectorResult objects
        vector_results: list[VectorResult] = []

        if not results["ids"] or not results["ids"][0]:
            return vector_results

        for i, chunk_id in enumerate(results["ids"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 1.0
            document = results["documents"][0][i] if results["documents"] else ""

            # Reconstruct chunk from metadata
            pages_str = metadata.get("pages", "1")
            pages = [int(p) for p in pages_str.split(",") if p]

            chunk = Chunk(
                chunk_id=chunk_id,
                content=document,
                article_number=metadata.get("article_number") or None,
                article_title=metadata.get("article_title", ""),
                chapter=metadata.get("chapter", ""),
                chapter_number=metadata.get("chapter_number") or None,
                coverage_type=metadata.get("coverage_type", ""),
                pages=pages,
                is_exclusion=metadata.get("is_exclusion", False),
                is_claim_doc=metadata.get("is_claim_doc", False),
            )

            # Convert distance to similarity score (cosine distance -> similarity)
            similarity = 1.0 - distance

            vector_results.append(
                VectorResult(
                    chunk=chunk,
                    score=similarity,
                    distance=distance,
                )
            )

        return vector_results

    def get_chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """Get a chunk by its ID.

        Args:
            chunk_id: Chunk identifier

        Returns:
            Chunk if found, None otherwise
        """
        result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])

        if not result["ids"]:
            return None

        metadata = result["metadatas"][0] if result["metadatas"] else {}
        document = result["documents"][0] if result["documents"] else ""

        pages_str = metadata.get("pages", "1")
        pages = [int(p) for p in pages_str.split(",") if p]

        return Chunk(
            chunk_id=chunk_id,
            content=document,
            article_number=metadata.get("article_number") or None,
            article_title=metadata.get("article_title", ""),
            chapter=metadata.get("chapter", ""),
            chapter_number=metadata.get("chapter_number") or None,
            coverage_type=metadata.get("coverage_type", ""),
            pages=pages,
            is_exclusion=metadata.get("is_exclusion", False),
            is_claim_doc=metadata.get("is_claim_doc", False),
        )
