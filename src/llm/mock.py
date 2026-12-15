import hashlib
import json
import re
from typing import Any
from src.utils import get_logger
logger = get_logger(__name__)

class MockLLMProvider:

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
        if '選擇工具' in user_msg or 'tool' in user_msg.lower():
            return self._mock_tool_selection(user_msg)
        if '生成回答' in user_msg or 'answer' in user_msg.lower():
            return self._mock_answer_generation(user_msg)
        if '改寫' in user_msg or 'rewrite' in user_msg.lower():
            return self._mock_query_rewrite(user_msg)
        return self._mock_generic_response(user_msg)

    def _mock_tool_selection(self, query: str) -> str:
        if '延誤' in query:
            tool = 'search_clauses'
            reason = '查詢班機或行李延誤相關條款'
        elif '遺失' in query:
            tool = 'search_clauses'
            reason = '查詢行李遺失相關條款'
        elif '理賠' in query or '文件' in query:
            tool = 'get_claim_documents'
            reason = '查詢理賠所需文件'
        elif '不保' in query or '不理賠' in query:
            tool = 'list_exclusions'
            reason = '查詢不保事項'
        elif '第' in query and '條' in query:
            tool = 'lookup_article'
            reason = '查詢特定條款內容'
        else:
            tool = 'search_clauses'
            reason = '進行一般條款搜尋'
        return json.dumps({'thought': f'用戶詢問關於{reason}的問題', 'tool': tool, 'tool_input': {'query': query}}, ensure_ascii=False)

    def _mock_query_rewrite(self, query: str) -> str:
        return json.dumps({'rewritten_queries': [query, f'{query} 保險條款', f'{query} 理賠條件']}, ensure_ascii=False)

    def _mock_answer_generation(self, query: str) -> str:
        return '[Mock Response] 根據旅遊不便險條款，相關規定如下：\n\n1. 【第三十條】班機延誤保險承保範圍：被保險人以乘客身分所搭乘之定期航班較預定出發時間延誤四小時以上者，保險公司依約定之保險金額給付保險金。\n\n2. 【第三十二條】理賠文件：需提供理賠申請書、機票及登機證、航空業者出具載有班機延誤期間之證明。\n\n📄 來源：第30條 (p.9)、第32條 (p.9)'

    def _mock_generic_response(self, query: str) -> str:
        query_hash = hashlib.md5(query.encode()).hexdigest()[:8]
        return f'[Mock Response #{query_hash}] 這是一個模擬回答。\n在實際運行時，系統會根據檢索到的條款內容生成具有來源依據的回答。\n📄 來源：第1條 (p.1)'

    def embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        embeddings = []
        for text in texts:
            text_hash = hashlib.sha256(text.encode()).digest()
            embedding = []
            for i in range(384):
                byte_val = text_hash[i % len(text_hash)]
                normalized = byte_val / 127.5 - 1.0
                embedding.append(normalized)
            embeddings.append(embedding)
        return embeddings

    def reset(self) -> None:
        self.call_count = 0
        self.call_history.clear()
