"""Tests for the retrieval system."""

import pytest

from src.ingestion import Chunk
from src.retrieval import BM25Retriever, HybridRetriever


class TestBM25Retriever:
    """Tests for BM25 retriever."""

    def test_tokenization_chinese(self):
        retriever = BM25Retriever()
        tokens = retriever._tokenize("班機延誤保險承保範圍")

        assert len(tokens) > 0
        assert isinstance(tokens, list)
        assert all(isinstance(t, str) for t in tokens)

    def test_tokenization_preserves_articles(self):
        retriever = BM25Retriever()
        tokens = retriever._tokenize("第三十條規定班機延誤四小時")

        assert "第三十條" in tokens or any("三十" in t for t in tokens)

    def test_index_and_search(self, sample_chunks: list[Chunk]):
        retriever = BM25Retriever(sample_chunks)

        results = retriever.search("班機延誤", top_k=3)

        assert len(results) > 0
        # Flight delay articles should rank high
        article_nums = [r.chunk.article_number for r in results]
        assert 30 in article_nums or 31 in article_nums or 32 in article_nums

    def test_coverage_filter(self, sample_chunks: list[Chunk]):
        retriever = BM25Retriever(sample_chunks)

        results = retriever.search(
            "保險", top_k=10, coverage_filter="班機延誤"
        )

        for result in results:
            assert result.chunk.coverage_type == "班機延誤"

    def test_exclusions_only(self, sample_chunks: list[Chunk]):
        retriever = BM25Retriever(sample_chunks)

        results = retriever.search(
            "不保事項", top_k=10, exclusions_only=True
        )

        for result in results:
            assert result.chunk.is_exclusion is True


class TestHybridRetriever:
    """Tests for hybrid retriever."""

    def test_search_returns_results(self, retriever: HybridRetriever):
        results = retriever.search("班機延誤理賠", top_k=3)

        assert len(results) > 0
        assert all(hasattr(r, "combined_score") for r in results)
        assert all(hasattr(r, "bm25_rank") for r in results)
        assert all(hasattr(r, "vector_rank") for r in results)

    def test_results_sorted_by_score(self, retriever: HybridRetriever):
        results = retriever.search("行李損失", top_k=5)

        scores = [r.combined_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_coverage_filter(self, retriever: HybridRetriever):
        results = retriever.search(
            "保險範圍",
            top_k=10,
            coverage_filter="行李損失",
        )

        for result in results:
            assert result.chunk.coverage_type == "行李損失"

    def test_exclusions_only(self, retriever: HybridRetriever):
        results = retriever.search(
            "不理賠",
            top_k=10,
            exclusions_only=True,
        )

        for result in results:
            assert result.chunk.is_exclusion is True

    def test_get_chunk_by_article(self, retriever: HybridRetriever):
        chunk = retriever.get_chunk_by_article(30)

        assert chunk is not None
        assert chunk.article_number == 30
        assert "班機延誤" in chunk.article_title

    def test_get_nonexistent_article(self, retriever: HybridRetriever):
        chunk = retriever.get_chunk_by_article(999)

        assert chunk is None


class TestRetrievalQuality:
    """Test retrieval quality for specific queries."""

    def test_flight_delay_query(self, retriever: HybridRetriever):
        """Flight delay queries should return flight delay articles."""
        results = retriever.search("什麼情況可以申請班機延誤理賠", top_k=5)

        article_nums = {r.chunk.article_number for r in results}
        # Should include article 30 (coverage scope) or 31 (exclusions) or 32 (documents)
        assert bool(article_nums & {30, 31, 32})

    def test_baggage_loss_query(self, retriever: HybridRetriever):
        """Baggage loss queries should return baggage articles."""
        results = retriever.search("行李遺失如何理賠", top_k=5)

        article_nums = {r.chunk.article_number for r in results}
        assert 39 in article_nums

    def test_exclusion_query(self, retriever: HybridRetriever):
        """Exclusion queries should return exclusion articles."""
        results = retriever.search("什麼情況不理賠", top_k=5)

        has_exclusion = any(r.chunk.is_exclusion for r in results)
        assert has_exclusion
