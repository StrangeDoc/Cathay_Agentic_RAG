import pickle
import re
from dataclasses import dataclass
from pathlib import Path
import jieba
from rank_bm25 import BM25Okapi
from src.ingestion import Chunk
from src.ingestion.chunker import matches_coverage
from src.utils import get_logger
logger = get_logger(__name__)

@dataclass
class BM25Result:
    chunk: Chunk
    score: float

class BM25Retriever:

    def __init__(self, chunks: list[Chunk] | None=None):
        self.chunks: list[Chunk] = chunks or []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        if self.chunks:
            self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        article_pattern = re.compile('第[一二三四五六七八九十百]+條')
        articles = article_pattern.findall(text)
        tokens = list(jieba.cut(text))
        tokens = [t.strip() for t in tokens if len(t.strip()) > 0]
        for article in articles:
            if article not in tokens:
                tokens.append(article)
        return tokens

    def _build_index(self) -> None:
        logger.info('building_bm25_index', chunk_count=len(self.chunks))
        self.tokenized_corpus = [self._tokenize(chunk.content) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info('bm25_index_built', vocab_size=len(set((t for doc in self.tokenized_corpus for t in doc))))

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._build_index()

    def search(self, query: str, top_k: int=10, coverage_filter: str | None=None, exclusions_only: bool=False, claim_docs_only: bool=False) -> list[BM25Result]:
        if not self.bm25 or not self.chunks:
            logger.warning('bm25_index_not_built')
            return []
        query_tokens = self._tokenize(query)
        logger.debug('bm25_query_tokens', tokens=query_tokens[:10])
        scores = self.bm25.get_scores(query_tokens)
        results: list[BM25Result] = []
        for idx, score in enumerate(scores):
            chunk = self.chunks[idx]
            if coverage_filter and (not matches_coverage(chunk, coverage_filter, by_article=exclusions_only or claim_docs_only)):
                continue
            if exclusions_only and (not chunk.is_exclusion):
                continue
            if claim_docs_only and (not chunk.is_claim_doc):
                continue
            results.append(BM25Result(chunk=chunk, score=float(score)))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'chunks': [c.to_dict() for c in self.chunks], 'tokenized_corpus': self.tokenized_corpus}
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        logger.info('bm25_index_saved', path=str(path))

    def load(self, path: Path | str) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'BM25 index not found: {path}')
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.chunks = [Chunk.from_dict(c) for c in data['chunks']]
        self.tokenized_corpus = data['tokenized_corpus']
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info('bm25_index_loaded', path=str(path), chunk_count=len(self.chunks))
