import hashlib
import json
import re
from typing import Any
from src.ingestion.chunker import detect_coverages
from src.utils import get_logger
logger = get_logger(__name__)

class MockLLMProvider:
    embedding_id = 'mock:char-bigram-384'
    EMBEDDING_DIM = 384
    QUESTION_PATTERN = re.compile('問題：(.*)')
    REWRITE_QUESTION_PATTERN = re.compile('最新問題：(.*)')
    HISTORY_PATTERN = re.compile('對話紀錄：\\n([\\s\\S]*?)\\n\\n最新問題：')
    ARTICLE_PATTERN = re.compile('第([一二三四五六七八九十百\\d]+)條')
    EVIDENCE_PATTERN = re.compile('【(第(\\d+)條[^】]*)】\\n([^\\n]*)\\n([^\\n]*)')
    DIGITS = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    EXCLUSION_WORDS = ('不保', '不理賠', '不可理賠', '不賠', '不給付', '不負理賠責任', '不承保', '除外')
    DOCUMENT_WORDS = ('文件', '資料', '證明', '檢具', '如何申請', '怎麼申請', '申請流程', '理賠流程')
    FOLLOW_UP_PREFIXES = ('那麼', '那', '這個', '這', '它', '如果是這樣', '所以')
    SPLIT_PATTERN = re.compile('[？?]')

    def __init__(self, response_scripts: dict[str, str] | None=None):
        self.response_scripts = response_scripts or {}
        self.call_count = 0
        self.call_history: list[dict[str, Any]] = []
        logger.info('initialized_mock_llm_provider')

    def chat(self, messages: list[dict[str, str]], temperature: float=0.1, max_tokens: int=2000, **kwargs: Any) -> str:
        self.call_count += 1
        self.call_history.append({'messages': messages, 'kwargs': kwargs})
        user_msg = ''
        for msg in reversed(messages):
            if msg.get('role') == 'user':
                user_msg = msg.get('content', '')
                break
        for pattern, response in self.response_scripts.items():
            if re.search(pattern, user_msg, re.IGNORECASE):
                return response
        return self._generate_mock_response(user_msg, messages)

    def _generate_mock_response(self, user_msg: str, messages: list[dict[str, str]]) -> str:
        if 'standalone_question' in user_msg:
            return self._mock_query_rewrite(user_msg)
        if '決定要使用哪個工具' in user_msg:
            return self._mock_tool_selection(user_msg)
        if '檢查以下回答是否有根據' in user_msg:
            return json.dumps({'is_grounded': True, 'missing_info': '', 'suggested_query': ''}, ensure_ascii=False)
        if '請生成回答' in user_msg:
            return self._mock_answer_generation(user_msg)
        return self._mock_generic_response(user_msg)

    @classmethod
    def _article_to_int(cls, text: str) -> int:
        if text.isdigit():
            return int(text)
        total, current = (0, 0)
        for ch in text:
            if ch == '百':
                total += (current or 1) * 100
                current = 0
            elif ch == '十':
                total += (current or 1) * 10
                current = 0
            else:
                current = cls.DIGITS.get(ch, 0)
        return total + current

    def _extract(self, pattern: re.Pattern, prompt: str) -> str:
        match = pattern.search(prompt)
        return match.group(1).strip() if match else prompt.strip()

    def _split_question(self, question: str) -> list[str]:
        parts = [p.strip(' ，,。') for p in self.SPLIT_PATTERN.split(question) if p.strip(' ，,。')]
        if len(parts) < 2:
            return []
        coverages = detect_coverages(question)
        topic = ' '.join(coverages)
        sub_queries = []
        for part in parts:
            if topic and (not detect_coverages(part)):
                part = f'{topic} {part}'
            sub_queries.append(part + '？')
        return sub_queries

    def _mock_tool_selection(self, prompt: str) -> str:
        question = self._extract(self.QUESTION_PATTERN, prompt)
        coverages = detect_coverages(question)
        article = self.ARTICLE_PATTERN.search(question)
        sub_queries = self._split_question(question)
        if sub_queries:
            return json.dumps({'thought': '這是一個複合問題，需要分解', 'decomposed_queries': sub_queries}, ensure_ascii=False)
        if article:
            tool, reason = ('lookup_article', '查詢特定條款內容')
            tool_input: dict[str, Any] = {'article_number': self._article_to_int(article.group(1))}
        elif any((w in question for w in self.EXCLUSION_WORDS)):
            tool, reason = ('list_exclusions', '查詢不保事項')
            tool_input = {'query': question}
        elif any((w in question for w in self.DOCUMENT_WORDS)):
            tool, reason = ('get_claim_documents', '查詢理賠所需文件')
            tool_input = {'query': question}
            if len(coverages) == 1:
                tool_input['coverage_filter'] = coverages[0]
        else:
            tool, reason = ('search_clauses', '進行一般條款搜尋')
            tool_input = {'query': question}
        return json.dumps({'thought': f'用戶詢問關於{reason}的問題', 'tool': tool, 'tool_input': tool_input}, ensure_ascii=False)

    def _mock_query_rewrite(self, prompt: str) -> str:
        question = self._extract(self.REWRITE_QUESTION_PATTERN, prompt)
        history_match = self.HISTORY_PATTERN.search(prompt)
        history = history_match.group(1) if history_match else ''
        rewritten = question
        if not detect_coverages(question):
            topic = ''
            for line in reversed(history.split('\n')):
                if line.startswith('用戶') and detect_coverages(line):
                    topic = detect_coverages(line)[0]
                    break
            if topic:
                body = question
                for prefix in self.FOLLOW_UP_PREFIXES:
                    if body.startswith(prefix):
                        body = body[len(prefix):]
                        break
                rewritten = f'{topic}{body}'
        return json.dumps({'standalone_question': rewritten}, ensure_ascii=False)

    def _mock_answer_generation(self, prompt: str) -> str:
        items = []
        sources = []
        for citation, number, heading, first_line in self.EVIDENCE_PATTERN.findall(prompt):
            body = first_line.strip()
            items.append(f'- {citation}：{body[:60]}')
            pages = re.search('\\(p\\.([^)]*)\\)', citation)
            sources.append(f'第{number}條 (p.{pages.group(1)})' if pages else f'第{number}條')
        if not items:
            return '[Mock Response] 檢索到的條款中沒有找到相關規定，請提供更多資訊。'
        unique_sources = list(dict.fromkeys(sources))
        return '[Mock Response] 根據檢索到的條款整理如下：\n\n' + '\n'.join(items) + f"\n\n📄 來源：{'、'.join(unique_sources)}"

    def _mock_generic_response(self, query: str) -> str:
        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
        return f'[Mock Response #{query_hash}] 這是一個模擬回答。\n在實際運行時，系統會根據檢索到的條款內容生成具有來源依據的回答。\n📄 來源：第1條 (p.1)'

    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        embeddings = []
        for text in texts:
            embedding = [0.0] * self.EMBEDDING_DIM
            compact = re.sub('\\s+', '', text)
            grams = [compact[i:i + 2] for i in range(len(compact) - 1)] or [compact]
            for gram in grams:
                index = int.from_bytes(hashlib.sha256(gram.encode()).digest()[:4], 'big') % self.EMBEDDING_DIM
                embedding[index] += 1.0
            embeddings.append(embedding)
        return embeddings

    def reset(self) -> None:
        self.call_count = 0
        self.call_history.clear()
