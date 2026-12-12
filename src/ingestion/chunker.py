"""Structure-aware document chunker for insurance policy documents.

Design Decision:
- Chunks by 條 (article) as the primary unit, since insurance policies
  are legally structured by numbered articles
- Preserves metadata: 章/節 (chapter/section), 條號 (article number),
  保障項目 (coverage type), and page numbers
- Handles multi-page articles by tracking page ranges
- Falls back to semantic chunking for unstructured content

Coverage Type Classification (保障項目):
- 班機延誤 (Flight Delay): Articles 30-32
- 行李延誤 (Baggage Delay): Articles 36-38
- 行李損失 (Baggage Loss): Articles 39-44
- 旅程取消 (Trip Cancellation): Articles 27-29
- 旅程更改 (Trip Alteration): Articles 33-35
- 不保事項 (Exclusions): Articles with 不保 in title
- 理賠文件 (Claim Documents): Articles with 理賠文件 in title
- 共同條款 (Common Provisions): Chapter 1
- 第三人責任 (Third-Party Liability): Chapter 2
- 急難救助 (Emergency Assistance): Chapter 5
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from .pdf_parser import PDFParser, ParsedPage
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A document chunk with metadata for retrieval and citation.

    Attributes:
        chunk_id: Unique identifier for the chunk
        content: Text content of the chunk
        article_number: Article number (條號), e.g., "30" for 第三十條
        article_title: Full article title, e.g., "班機延誤保險承保範圍"
        chapter: Chapter name (章), e.g., "個人海外旅行不便保險"
        chapter_number: Chapter number, e.g., 3
        coverage_type: Coverage category for filtering
        pages: List of page numbers where this chunk appears
        is_exclusion: Whether this is an exclusion clause (不保事項)
        is_claim_doc: Whether this describes required claim documents
    """

    chunk_id: str
    content: str
    article_number: int | None = None
    article_title: str = ""
    chapter: str = ""
    chapter_number: int | None = None
    coverage_type: str = ""
    pages: list[int] = field(default_factory=list)
    is_exclusion: bool = False
    is_claim_doc: bool = False

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "article_number": self.article_number,
            "article_title": self.article_title,
            "chapter": self.chapter,
            "chapter_number": self.chapter_number,
            "coverage_type": self.coverage_type,
            "pages": self.pages,
            "is_exclusion": self.is_exclusion,
            "is_claim_doc": self.is_claim_doc,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        """Create from dictionary."""
        return cls(**data)

    @property
    def citation(self) -> str:
        """Generate citation string for this chunk."""
        parts = []
        if self.article_number:
            parts.append(f"第{self.article_number}條")
        if self.article_title:
            parts.append(self.article_title)
        if self.pages:
            page_str = ", ".join(str(p) for p in self.pages)
            parts.append(f"(p.{page_str})")
        return " ".join(parts) if parts else self.chunk_id


# Article number to coverage type mapping
ARTICLE_COVERAGE_MAP: dict[int, str] = {
    # Common provisions
    **{i: "共同條款" for i in range(1, 18)},
    # Third-party liability
    **{i: "第三人責任保險" for i in range(18, 27)},
    # Trip cancellation
    **{i: "旅程取消" for i in range(27, 30)},
    # Flight delay
    **{i: "班機延誤" for i in range(30, 33)},
    # Trip alteration
    **{i: "旅程更改" for i in range(33, 36)},
    # Baggage delay
    **{i: "行李延誤" for i in range(36, 39)},
    # Baggage loss
    **{i: "行李損失" for i in range(39, 48)},
    # Travel document loss is included in baggage section (45-47)
    45: "旅行文件損失",
    46: "旅行文件損失",
    47: "旅行文件損失",
    # Compensation insurance
    **{i: "個人海外旅行補償" for i in range(48, 73)},
    # Emergency assistance
    **{i: "急難救助" for i in range(73, 83)},
}

# Chapter number to name mapping
CHAPTER_NAMES: dict[int, str] = {
    1: "共同條款",
    2: "第三人責任保險",
    3: "個人海外旅行不便保險",
    4: "個人海外旅行補償保險",
    5: "海外旅行急難救助保險",
}


class InsuranceDocumentChunker:
    """Structure-aware chunker for insurance policy documents.

    Design Decisions:
    - Primary chunking unit: 條 (article) - preserves legal structure
    - Metadata extraction: 章/節/條號/保障項目 for filtering
    - Multi-page handling: tracks page ranges per article
    - Exclusion detection: identifies 不保事項 for special handling
    """

    # Regex patterns for structure detection
    CHAPTER_PATTERN = re.compile(r"第([一二三四五六七八九十]+)章\s*(.+?)(?:\n|$)")
    ARTICLE_PATTERN = re.compile(
        r"第([一二三四五六七八九十百]+)條\s*(.+?)(?:\n|$)"
    )
    ARTICLE_NUMBER_PATTERN = re.compile(r"第([一二三四五六七八九十百]+)條")

    # Chinese numeral conversion
    CHINESE_NUMERALS = {
        "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
        "百": 100,
    }

    def __init__(self, pdf_path: Path | str | None = None):
        """Initialize chunker.

        Args:
            pdf_path: Path to PDF file. If None, use chunk_text() directly.
        """
        self.pdf_path = Path(pdf_path) if pdf_path else None
        self.chunks: list[Chunk] = []
        logger.info("initialized_chunker", pdf_path=str(pdf_path) if pdf_path else None)

    def _chinese_to_int(self, chinese_num: str) -> int:
        """Convert Chinese numeral to integer.

        Examples:
            一 -> 1
            十 -> 10
            十一 -> 11
            二十 -> 20
            二十一 -> 21
            三十九 -> 39
            八十二 -> 82
        """
        if not chinese_num:
            return 0

        result = 0
        temp = 0

        for char in chinese_num:
            if char == "十":
                if temp == 0:
                    temp = 1
                result += temp * 10
                temp = 0
            elif char == "百":
                if temp == 0:
                    temp = 1
                result += temp * 100
                temp = 0
            elif char in self.CHINESE_NUMERALS:
                temp = self.CHINESE_NUMERALS[char]

        result += temp
        return result

    def _detect_coverage_type(self, article_num: int, article_title: str) -> str:
        """Determine coverage type from article number and title."""
        # Check title keywords first
        if "不保" in article_title:
            return "不保事項"
        if "理賠文件" in article_title:
            return "理賠文件"
        if "班機延誤" in article_title:
            return "班機延誤"
        if "行李延誤" in article_title:
            return "行李延誤"
        if "行李損失" in article_title or "行李" in article_title:
            return "行李損失"
        if "旅程取消" in article_title:
            return "旅程取消"
        if "旅程更改" in article_title:
            return "旅程更改"

        # Fall back to article number mapping
        return ARTICLE_COVERAGE_MAP.get(article_num, "其他")

    def _get_chapter_for_article(self, article_num: int) -> tuple[int, str]:
        """Get chapter number and name for an article number."""
        if article_num <= 17:
            return 1, CHAPTER_NAMES[1]
        elif article_num <= 26:
            return 2, CHAPTER_NAMES[2]
        elif article_num <= 47:
            return 3, CHAPTER_NAMES[3]
        elif article_num <= 72:
            return 4, CHAPTER_NAMES[4]
        else:
            return 5, CHAPTER_NAMES[5]

    def chunk_from_pdf(self) -> list[Chunk]:
        """Parse PDF and chunk by article structure.

        Returns:
            List of Chunk objects with metadata

        Raises:
            ValueError: If no PDF path was provided
        """
        if not self.pdf_path:
            raise ValueError("No PDF path provided. Use chunk_text() instead.")

        parser = PDFParser(self.pdf_path)
        pages = parser.parse()
        return self.chunk_pages(pages)

    def chunk_pages(self, pages: list[ParsedPage]) -> list[Chunk]:
        """Chunk parsed pages by article structure.

        Args:
            pages: List of ParsedPage objects

        Returns:
            List of Chunk objects
        """
        # Combine all text with page markers for processing
        full_text = ""
        page_positions: list[tuple[int, int, int]] = []  # (start, end, page_num)

        for page in pages:
            start = len(full_text)
            full_text += page.text + "\n"
            end = len(full_text)
            page_positions.append((start, end, page.page_number))

        return self.chunk_text(full_text, page_positions)

    def chunk_text(
        self,
        text: str,
        page_positions: list[tuple[int, int, int]] | None = None,
    ) -> list[Chunk]:
        """Chunk text by article structure.

        Args:
            text: Full document text
            page_positions: Optional list of (start, end, page_num) tuples

        Returns:
            List of Chunk objects
        """
        self.chunks = []
        current_chapter_num = 0
        current_chapter_name = ""

        # Find all chapter markers
        chapter_matches = list(self.CHAPTER_PATTERN.finditer(text))
        chapter_positions = {m.start(): m for m in chapter_matches}

        # Find all article markers
        article_matches = list(self.ARTICLE_PATTERN.finditer(text))

        if not article_matches:
            logger.warning("no_articles_found", text_length=len(text))
            # Fall back to simple chunking
            return self._fallback_chunk(text, page_positions)

        # Process each article
        for i, match in enumerate(article_matches):
            article_start = match.start()
            article_end = (
                article_matches[i + 1].start()
                if i + 1 < len(article_matches)
                else len(text)
            )

            # Update current chapter
            for pos, chapter_match in sorted(chapter_positions.items()):
                if pos <= article_start:
                    chinese_num = chapter_match.group(1)
                    current_chapter_num = self._chinese_to_int(chinese_num)
                    current_chapter_name = chapter_match.group(2).strip()

            # Extract article info
            article_num_chinese = match.group(1)
            article_title = match.group(2).strip()
            article_num = self._chinese_to_int(article_num_chinese)
            article_content = text[article_start:article_end].strip()

            # Determine pages this article spans
            pages_in_chunk = self._find_pages_for_range(
                article_start, article_end, page_positions
            )

            # Determine coverage type
            coverage_type = self._detect_coverage_type(article_num, article_title)

            # Get chapter info if not already detected
            if not current_chapter_name:
                current_chapter_num, current_chapter_name = self._get_chapter_for_article(
                    article_num
                )

            chunk = Chunk(
                chunk_id=f"article_{article_num}",
                content=article_content,
                article_number=article_num,
                article_title=article_title,
                chapter=current_chapter_name,
                chapter_number=current_chapter_num,
                coverage_type=coverage_type,
                pages=pages_in_chunk,
                is_exclusion="不保" in article_title,
                is_claim_doc="理賠文件" in article_title,
            )
            self.chunks.append(chunk)

        logger.info(
            "chunking_complete",
            chunk_count=len(self.chunks),
            exclusion_count=sum(1 for c in self.chunks if c.is_exclusion),
            claim_doc_count=sum(1 for c in self.chunks if c.is_claim_doc),
        )

        return self.chunks

    def _find_pages_for_range(
        self,
        start: int,
        end: int,
        page_positions: list[tuple[int, int, int]] | None,
    ) -> list[int]:
        """Find which pages a text range spans."""
        if not page_positions:
            return [1]  # Default to page 1 if no info

        pages = []
        for page_start, page_end, page_num in page_positions:
            # Check if ranges overlap
            if start < page_end and end > page_start:
                pages.append(page_num)
        return pages or [1]

    def _fallback_chunk(
        self,
        text: str,
        page_positions: list[tuple[int, int, int]] | None,
        chunk_size: int = 1000,
        overlap: int = 200,
    ) -> list[Chunk]:
        """Fallback chunking by size when structure detection fails."""
        logger.warning("using_fallback_chunking")
        chunks = []
        start = 0
        chunk_num = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            content = text[start:end]
            pages = self._find_pages_for_range(start, end, page_positions)

            chunks.append(
                Chunk(
                    chunk_id=f"fallback_{chunk_num}",
                    content=content,
                    pages=pages,
                    coverage_type="未分類",
                )
            )
            chunk_num += 1
            start = end - overlap if end < len(text) else end

        return chunks

    def get_chunks_by_coverage(self, coverage_type: str) -> list[Chunk]:
        """Filter chunks by coverage type."""
        return [c for c in self.chunks if c.coverage_type == coverage_type]

    def get_exclusion_chunks(self) -> list[Chunk]:
        """Get all exclusion (不保事項) chunks."""
        return [c for c in self.chunks if c.is_exclusion]

    def get_claim_document_chunks(self) -> list[Chunk]:
        """Get all claim document (理賠文件) chunks."""
        return [c for c in self.chunks if c.is_claim_doc]

    def get_chunk_by_article(self, article_number: int) -> Chunk | None:
        """Get chunk by article number."""
        for chunk in self.chunks:
            if chunk.article_number == article_number:
                return chunk
        return None
