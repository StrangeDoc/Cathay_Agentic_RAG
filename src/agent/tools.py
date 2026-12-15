import inspect
import re
from dataclasses import dataclass
from typing import Any
from src.ingestion import Chunk
from src.ingestion.chunker import coverage_of_article, detect_coverages, normalize_coverage
from src.retrieval import HybridRetriever
from src.utils import get_logger
logger = get_logger(__name__)

@dataclass
class ToolResult:
    tool_name: str
    success: bool
    chunks: list[Chunk]
    message: str
    metadata: dict[str, Any] | None = None

class AgentTools:
    TOOL_DESCRIPTIONS = {'search_clauses': "搜尋保險條款。用於一般性問題，會同時使用關鍵字和語意搜尋。參數：query (搜尋詞，需為完整問題或關鍵字), coverage_filter (可選，限定保障類型如'班機延誤'、'行李延誤'、'行李損失'、'旅程取消'、'旅程更改')", 'lookup_article': '查詢特定條款。當知道條號時使用。參數：article_number (條號數字，如30代表第三十條)', 'list_exclusions': '列出不保事項。用於回答「什麼不理賠」相關問題。參數：coverage_filter (可選，限定特定保障項目的不保事項), query (可選，用於排序的問題)', 'get_claim_documents': '查詢理賠所需文件。用於回答「需要什麼文件」「如何申請理賠」相關問題。參數：coverage_filter (建議填寫，限定保障項目，如班機延誤、行李延誤、行李損失), query (可選，原始問題)', 'clarify_question': '請求用戶澄清問題。當問題模糊或需要更多資訊時使用。參數：clarification_request (要詢問用戶的問題)'}

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        logger.info('initialized_agent_tools')

    def get_tool_descriptions(self) -> dict[str, str]:
        return self.TOOL_DESCRIPTIONS.copy()

    def call_tool(self, tool_name: str, **kwargs: Any) -> ToolResult:
        tool_methods = {'search_clauses': self.search_clauses, 'lookup_article': self.lookup_article, 'list_exclusions': self.list_exclusions, 'get_claim_documents': self.get_claim_documents, 'clarify_question': self.clarify_question}
        if tool_name not in tool_methods:
            return ToolResult(tool_name=tool_name, success=False, chunks=[], message=f'未知的工具：{tool_name}')
        method = tool_methods[tool_name]
        accepted = set(inspect.signature(method).parameters)
        dropped = sorted((k for k in kwargs if k not in accepted))
        if dropped:
            logger.warning('tool_args_dropped', tool=tool_name, dropped=dropped)
        call_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        try:
            return method(**call_kwargs)
        except Exception as e:
            logger.error('tool_call_failed', tool=tool_name, error=str(e))
            return ToolResult(tool_name=tool_name, success=False, chunks=[], message=f'工具執行失敗：{str(e)}')

    def search_clauses(self, query: str, coverage_filter: str | None=None, top_k: int | None=None) -> ToolResult:
        coverage_filter = normalize_coverage(coverage_filter)
        logger.info('search_clauses', query=query, filter=coverage_filter)
        results = self.retriever.search(query=query, top_k=top_k, coverage_filter=coverage_filter)
        chunks = [r.chunk for r in results]
        if chunks:
            articles = [f'第{c.article_number}條' for c in chunks if c.article_number]
            message = f"找到 {len(chunks)} 個相關條款：{', '.join(articles[:5])}"
        else:
            message = '未找到相關條款'
        return ToolResult(tool_name='search_clauses', success=bool(chunks), chunks=chunks, message=message, metadata={'query': query, 'coverage_filter': coverage_filter})

    def lookup_article(self, article_number: int | str) -> ToolResult:
        article_number = int(str(article_number).strip())
        logger.info('lookup_article', article_number=article_number)
        chunk = self.retriever.get_chunk_by_article(article_number)
        if chunk:
            return ToolResult(tool_name='lookup_article', success=True, chunks=[chunk], message=f'找到第{article_number}條：{chunk.article_title}', metadata={'article_number': article_number})
        else:
            return ToolResult(tool_name='lookup_article', success=False, chunks=[], message=f'未找到第{article_number}條', metadata={'article_number': article_number})

    def list_exclusions(self, coverage_filter: str | None=None, query: str | None=None, top_k: int=10) -> ToolResult:
        coverage_filter = normalize_coverage(coverage_filter)
        logger.info('list_exclusions', filter=coverage_filter)
        catalog = [c for c in self.retriever.bm25.chunks if c.is_exclusion]
        if not catalog:
            catalog = [c for c in self.retriever.vector.chunks if c.is_exclusion]
        coverages = [coverage_filter] if coverage_filter else detect_coverages(query or '')
        if coverages:
            catalog = [c for c in catalog if coverage_of_article(c.article_number) in coverages or (c.chapter_number or 0) == 1]
            catalog.sort(key=lambda c: c.article_number or 0)
            chunks = catalog[:max(top_k, len(catalog))]
        else:
            core = [c for c in catalog if (c.chapter_number or 0) <= 3 or self._names_rider(c, query or '')]
            core.sort(key=lambda c: (c.chapter_number or 0, c.article_number or 0))
            chunks = core
        if chunks:
            articles = [f'第{c.article_number}條' for c in chunks if c.article_number]
            message = f"找到 {len(chunks)} 個不保事項條款：{', '.join(articles)}"
        else:
            message = '未找到不保事項條款'
        return ToolResult(tool_name='list_exclusions', success=bool(chunks), chunks=chunks, message=message, metadata={'coverage_filter': coverage_filter})

    def _names_rider(self, chunk: Chunk, query: str) -> bool:
        product = re.match('^(.{2,}?)保險', chunk.article_title or '')
        if product and product.group(1) in query:
            return True
        coverage = coverage_of_article(chunk.article_number)
        return bool(coverage) and coverage in query

    def get_claim_documents(self, coverage_filter: str | None=None, query: str | None=None, top_k: int=10) -> ToolResult:
        coverage_filter = normalize_coverage(coverage_filter)
        coverages = [coverage_filter] if coverage_filter else detect_coverages(query or '')
        logger.info('get_claim_documents', filter=coverage_filter, coverages=coverages)
        chunks: list[Chunk] = []
        for coverage in coverages or [None]:
            search_query = f"{query or ''} {coverage or ''} 理賠文件 申請理賠 應檢具".strip()
            results = self.retriever.search(query=search_query, top_k=top_k, coverage_filter=coverage, claim_docs_only=True)
            for r in results:
                if r.chunk not in chunks:
                    chunks.append(r.chunk)
        if chunks:
            articles = [f'第{c.article_number}條' for c in chunks if c.article_number]
            message = f"找到 {len(chunks)} 個理賠文件條款：{', '.join(articles)}"
        else:
            results = self.retriever.search(query=f"{query or ''} 理賠文件 申請理賠 應檢具".strip(), top_k=top_k, coverage_filter=coverage_filter)
            chunks = [r.chunk for r in results]
            if chunks:
                message = f'找到 {len(chunks)} 個可能包含理賠文件資訊的條款'
            else:
                message = '未找到理賠文件相關條款'
        return ToolResult(tool_name='get_claim_documents', success=bool(chunks), chunks=chunks, message=message, metadata={'coverage_filter': coverage_filter, 'coverages': coverages})

    def clarify_question(self, clarification_request: str) -> ToolResult:
        logger.info('clarify_question', request=clarification_request)
        return ToolResult(tool_name='clarify_question', success=True, chunks=[], message=clarification_request, metadata={'needs_clarification': True})
