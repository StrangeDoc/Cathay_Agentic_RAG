"""Tests for the document chunker."""

import pytest

from src.ingestion import Chunk, InsuranceDocumentChunker


class TestChineseNumeralConversion:
    """Test Chinese numeral to integer conversion."""

    def test_single_digits(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._chinese_to_int("一") == 1
        assert chunker._chinese_to_int("五") == 5
        assert chunker._chinese_to_int("九") == 9

    def test_ten(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._chinese_to_int("十") == 10

    def test_teens(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._chinese_to_int("十一") == 11
        assert chunker._chinese_to_int("十五") == 15
        assert chunker._chinese_to_int("十九") == 19

    def test_twenties_and_beyond(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._chinese_to_int("二十") == 20
        assert chunker._chinese_to_int("二十一") == 21
        assert chunker._chinese_to_int("三十九") == 39
        assert chunker._chinese_to_int("八十二") == 82

    def test_empty_string(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._chinese_to_int("") == 0


class TestCoverageTypeDetection:
    """Test coverage type detection from article info."""

    def test_exclusion_detection(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._detect_coverage_type(31, "班機延誤保險特別不保事項") == "不保事項"
        assert chunker._detect_coverage_type(4, "共同不保事項") == "不保事項"

    def test_claim_doc_detection(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._detect_coverage_type(32, "班機延誤保險理賠文件") == "理賠文件"
        assert chunker._detect_coverage_type(43, "行李損失保險理賠文件") == "理賠文件"

    def test_flight_delay_detection(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._detect_coverage_type(30, "班機延誤保險承保範圍") == "班機延誤"

    def test_baggage_detection(self):
        chunker = InsuranceDocumentChunker()
        assert chunker._detect_coverage_type(36, "行李延誤保險承保範圍") == "行李延誤"
        assert chunker._detect_coverage_type(39, "行李損失保險承保範圍") == "行李損失"


class TestTextChunking:
    """Test text chunking functionality."""

    def test_chunk_simple_article(self):
        chunker = InsuranceDocumentChunker()
        text = """第一條 保險契約之構成
本保險契約之條款、附加保險、附加條款、批單及與本保險契約有關之要保書，均為本保
險契約之一部分。

第二條 承保範圍
本保險契約之承保範圍，得經雙方當事人同意後就下列兩種以上類別同時訂之。"""

        chunks = chunker.chunk_text(text)

        assert len(chunks) == 2
        assert chunks[0].article_number == 1
        assert chunks[1].article_number == 2
        assert "保險契約之構成" in chunks[0].article_title
        assert "承保範圍" in chunks[1].article_title

    def test_chunk_with_chapter(self):
        chunker = InsuranceDocumentChunker()
        text = """第一章 共同條款
第一條 保險契約之構成
本保險契約之條款內容。

第二章 第三人責任保險
第十八條 承保範圍
被保險人於本保險契約保險期間內。"""

        chunks = chunker.chunk_text(text)

        assert len(chunks) == 2
        # First chunk should be in chapter 1
        assert chunks[0].chapter_number == 1 or "共同條款" in chunks[0].chapter
        # Second chunk should be in chapter 2
        assert chunks[1].chapter_number == 2 or "第三人責任" in chunks[1].chapter

    def test_exclusion_flag(self):
        chunker = InsuranceDocumentChunker()
        text = """第四條 共同不保事項
被保險人直接或間接因下列事項所致之損失，本公司不負理賠責任：
一、被保險人犯罪行為。"""

        chunks = chunker.chunk_text(text)

        assert len(chunks) == 1
        assert chunks[0].is_exclusion is True

    def test_claim_doc_flag(self):
        chunker = InsuranceDocumentChunker()
        text = """第三十二條 班機延誤保險理賠文件
被保險人向本公司申請理賠時，應檢具下列文件：
一、理賠申請書。"""

        chunks = chunker.chunk_text(text)

        assert len(chunks) == 1
        assert chunks[0].is_claim_doc is True


class TestChunkDataclass:
    """Test Chunk dataclass methods."""

    def test_to_dict(self):
        chunk = Chunk(
            chunk_id="article_30",
            content="Test content",
            article_number=30,
            article_title="Test Title",
            pages=[9, 10],
        )

        d = chunk.to_dict()

        assert d["chunk_id"] == "article_30"
        assert d["article_number"] == 30
        assert d["pages"] == [9, 10]

    def test_from_dict(self):
        data = {
            "chunk_id": "article_30",
            "content": "Test content",
            "article_number": 30,
            "article_title": "Test Title",
            "chapter": "Test Chapter",
            "chapter_number": 3,
            "coverage_type": "班機延誤",
            "pages": [9],
            "is_exclusion": False,
            "is_claim_doc": False,
        }

        chunk = Chunk.from_dict(data)

        assert chunk.chunk_id == "article_30"
        assert chunk.article_number == 30
        assert chunk.coverage_type == "班機延誤"

    def test_citation_property(self):
        chunk = Chunk(
            chunk_id="article_30",
            content="Test",
            article_number=30,
            article_title="班機延誤保險",
            pages=[9, 10],
        )

        citation = chunk.citation

        assert "第30條" in citation
        assert "p.9" in citation or "p.10" in citation
