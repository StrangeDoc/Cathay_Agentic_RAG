import re
from dataclasses import dataclass, field
from pathlib import Path
from .pdf_parser import PDFParser, ParsedPage
from src.utils import get_logger
logger = get_logger(__name__)

@dataclass
class Chunk:
    chunk_id: str
    content: str
    article_number: int | None = None
    article_title: str = ''
    chapter: str = ''
    chapter_number: int | None = None
    coverage_type: str = ''
    pages: list[int] = field(default_factory=list)
    is_exclusion: bool = False
    is_claim_doc: bool = False

    def to_dict(self) -> dict:
        return {'chunk_id': self.chunk_id, 'content': self.content, 'article_number': self.article_number, 'article_title': self.article_title, 'chapter': self.chapter, 'chapter_number': self.chapter_number, 'coverage_type': self.coverage_type, 'pages': self.pages, 'is_exclusion': self.is_exclusion, 'is_claim_doc': self.is_claim_doc}

    @classmethod
    def from_dict(cls, data: dict) -> 'Chunk':
        return cls(**data)

    @property
    def citation(self) -> str:
        parts = []
        if self.article_number:
            parts.append(f'第{self.article_number}條')
        if self.article_title:
            parts.append(self.article_title)
        if self.pages:
            page_str = ', '.join((str(p) for p in self.pages))
            parts.append(f'(p.{page_str})')
        return ' '.join(parts) if parts else self.chunk_id
ARTICLE_COVERAGE_MAP: dict[int, str] = {**{i: '共同條款' for i in range(1, 18)}, **{i: '第三人責任保險' for i in range(18, 27)}, **{i: '旅程取消' for i in range(27, 30)}, **{i: '班機延誤' for i in range(30, 33)}, **{i: '旅程更改' for i in range(33, 36)}, **{i: '行李延誤' for i in range(36, 39)}, **{i: '行李損失' for i in range(39, 48)}, 45: '旅行文件損失', 46: '旅行文件損失', 47: '旅行文件損失', **{i: '個人海外旅行補償' for i in range(48, 73)}, **{i: '急難救助' for i in range(73, 83)}}
CHAPTER_NAMES: dict[int, str] = {1: '共同條款', 2: '第三人責任保險', 3: '個人海外旅行不便保險', 4: '個人海外旅行補償保險', 5: '海外旅行急難救助保險'}

class InsuranceDocumentChunker:
    CHAPTER_PATTERN = re.compile('第([一二三四五六七八九十]+)章\\s*(.+?)(?:\\n|$)')
    ARTICLE_PATTERN = re.compile('第([一二三四五六七八九十百]+)條\\s*(.+?)(?:\\n|$)')
    ARTICLE_NUMBER_PATTERN = re.compile('第([一二三四五六七八九十百]+)條')
    CHINESE_NUMERALS = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '百': 100}

    def __init__(self, pdf_path: Path | str | None=None):
        self.pdf_path = Path(pdf_path) if pdf_path else None
        self.chunks: list[Chunk] = []
        logger.info('initialized_chunker', pdf_path=str(pdf_path) if pdf_path else None)

    def _chinese_to_int(self, chinese_num: str) -> int:
        if not chinese_num:
            return 0
        result = 0
        temp = 0
        for char in chinese_num:
            if char == '十':
                if temp == 0:
                    temp = 1
                result += temp * 10
                temp = 0
            elif char == '百':
                if temp == 0:
                    temp = 1
                result += temp * 100
                temp = 0
            elif char in self.CHINESE_NUMERALS:
                temp = self.CHINESE_NUMERALS[char]
        result += temp
        return result

    def _detect_coverage_type(self, article_num: int, article_title: str) -> str:
        if '不保' in article_title:
            return '不保事項'
        if '理賠文件' in article_title:
            return '理賠文件'
        if '班機延誤' in article_title:
            return '班機延誤'
        if '行李延誤' in article_title:
            return '行李延誤'
        if '行李損失' in article_title or '行李' in article_title:
            return '行李損失'
        if '旅程取消' in article_title:
            return '旅程取消'
        if '旅程更改' in article_title:
            return '旅程更改'
        return ARTICLE_COVERAGE_MAP.get(article_num, '其他')

    def _get_chapter_for_article(self, article_num: int) -> tuple[int, str]:
        if article_num <= 17:
            return (1, CHAPTER_NAMES[1])
        elif article_num <= 26:
            return (2, CHAPTER_NAMES[2])
        elif article_num <= 47:
            return (3, CHAPTER_NAMES[3])
        elif article_num <= 72:
            return (4, CHAPTER_NAMES[4])
        else:
            return (5, CHAPTER_NAMES[5])

    def chunk_from_pdf(self) -> list[Chunk]:
        if not self.pdf_path:
            raise ValueError('No PDF path provided. Use chunk_text() instead.')
        parser = PDFParser(self.pdf_path)
        pages = parser.parse()
        return self.chunk_pages(pages)

    def chunk_pages(self, pages: list[ParsedPage]) -> list[Chunk]:
        full_text = ''
        page_positions: list[tuple[int, int, int]] = []
        for page in pages:
            start = len(full_text)
            full_text += page.text + '\n'
            end = len(full_text)
            page_positions.append((start, end, page.page_number))
        return self.chunk_text(full_text, page_positions)

    def chunk_text(self, text: str, page_positions: list[tuple[int, int, int]] | None=None) -> list[Chunk]:
        self.chunks = []
        current_chapter_num = 0
        current_chapter_name = ''
        chapter_matches = list(self.CHAPTER_PATTERN.finditer(text))
        chapter_positions = {m.start(): m for m in chapter_matches}
        article_matches = list(self.ARTICLE_PATTERN.finditer(text))
        if not article_matches:
            logger.warning('no_articles_found', text_length=len(text))
            return self._fallback_chunk(text, page_positions)
        for i, match in enumerate(article_matches):
            article_start = match.start()
            article_end = article_matches[i + 1].start() if i + 1 < len(article_matches) else len(text)
            for pos, chapter_match in sorted(chapter_positions.items()):
                if pos <= article_start:
                    chinese_num = chapter_match.group(1)
                    current_chapter_num = self._chinese_to_int(chinese_num)
                    current_chapter_name = chapter_match.group(2).strip()
            article_num_chinese = match.group(1)
            article_title = match.group(2).strip()
            article_num = self._chinese_to_int(article_num_chinese)
            article_content = text[article_start:article_end].strip()
            pages_in_chunk = self._find_pages_for_range(article_start, article_end, page_positions)
            coverage_type = self._detect_coverage_type(article_num, article_title)
            if not current_chapter_name:
                current_chapter_num, current_chapter_name = self._get_chapter_for_article(article_num)
            base_id = f'article_{article_num}_ch{current_chapter_num}' if current_chapter_num else f'article_{article_num}'
            chunk_id = base_id
            existing_ids = {c.chunk_id for c in self.chunks}
            suffix = 2
            while chunk_id in existing_ids:
                chunk_id = f'{base_id}_{suffix}'
                suffix += 1
            chunk = Chunk(chunk_id=chunk_id, content=article_content, article_number=article_num, article_title=article_title, chapter=current_chapter_name, chapter_number=current_chapter_num, coverage_type=coverage_type, pages=pages_in_chunk, is_exclusion='不保' in article_title, is_claim_doc='理賠文件' in article_title)
            self.chunks.append(chunk)
        logger.info('chunking_complete', chunk_count=len(self.chunks), exclusion_count=sum((1 for c in self.chunks if c.is_exclusion)), claim_doc_count=sum((1 for c in self.chunks if c.is_claim_doc)))
        return self.chunks

    def _find_pages_for_range(self, start: int, end: int, page_positions: list[tuple[int, int, int]] | None) -> list[int]:
        if not page_positions:
            return [1]
        pages = []
        for page_start, page_end, page_num in page_positions:
            if start < page_end and end > page_start:
                pages.append(page_num)
        return pages or [1]

    def _fallback_chunk(self, text: str, page_positions: list[tuple[int, int, int]] | None, chunk_size: int=1000, overlap: int=200) -> list[Chunk]:
        logger.warning('using_fallback_chunking')
        chunks = []
        start = 0
        chunk_num = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            content = text[start:end]
            pages = self._find_pages_for_range(start, end, page_positions)
            chunks.append(Chunk(chunk_id=f'fallback_{chunk_num}', content=content, pages=pages, coverage_type='未分類'))
            chunk_num += 1
            start = end - overlap if end < len(text) else end
        return chunks

    def get_chunks_by_coverage(self, coverage_type: str) -> list[Chunk]:
        return [c for c in self.chunks if c.coverage_type == coverage_type]

    def get_exclusion_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.is_exclusion]

    def get_claim_document_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.is_claim_doc]

    def get_chunk_by_article(self, article_number: int) -> Chunk | None:
        for chunk in self.chunks:
            if chunk.article_number == article_number:
                return chunk
        return None
