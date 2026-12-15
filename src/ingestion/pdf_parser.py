import re
from dataclasses import dataclass
from pathlib import Path
import pdfplumber
from pypdf import PdfReader
from src.utils import get_logger
logger = get_logger(__name__)
PAGE_FOOTER_PATTERN = re.compile('^\\s*\\d{1,3}\\s*$')

def strip_page_footer(text: str) -> str:
    lines = text.rstrip('\n').split('\n')
    if lines and PAGE_FOOTER_PATTERN.match(lines[-1]):
        lines = lines[:-1]
    return '\n'.join(lines)

@dataclass
class ParsedPage:
    page_number: int
    text: str
    char_count: int

    @property
    def is_empty(self) -> bool:
        return self.char_count == 0 or not self.text.strip()

class PDFParser:

    def __init__(self, pdf_path: Path | str):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f'PDF file not found: {self.pdf_path}')
        logger.info('initialized_pdf_parser', path=str(self.pdf_path))

    def parse(self) -> list[ParsedPage]:
        try:
            return self._parse_with_pdfplumber()
        except Exception as e:
            logger.warning('pdfplumber_failed', error=str(e), fallback='pypdf')
            try:
                return self._parse_with_pypdf()
            except Exception as e2:
                raise RuntimeError(f'Failed to parse PDF with both methods: {e}, {e2}') from e2

    def _parse_with_pdfplumber(self) -> list[ParsedPage]:
        pages = []
        with pdfplumber.open(self.pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = strip_page_footer(page.extract_text() or '')
                pages.append(ParsedPage(page_number=i + 1, text=text, char_count=len(text)))
        logger.info('parsed_with_pdfplumber', page_count=len(pages))
        return pages

    def _parse_with_pypdf(self) -> list[ParsedPage]:
        pages = []
        reader = PdfReader(self.pdf_path)
        for i, page in enumerate(reader.pages):
            text = strip_page_footer(page.extract_text() or '')
            pages.append(ParsedPage(page_number=i + 1, text=text, char_count=len(text)))
        logger.info('parsed_with_pypdf', page_count=len(pages))
        return pages

    def get_full_text(self) -> str:
        pages = self.parse()
        return '\n\n'.join((f'[Page {p.page_number}]\n{p.text}' for p in pages))
