import json
import re
from dataclasses import dataclass, field
from typing import Any
from src.config import Settings, get_settings
from src.ingestion import Chunk
from src.ingestion.chunker import coverage_of_article, detect_coverages, matches_coverage
from src.llm import LLMProvider
from src.utils import get_logger
from .memory import ConversationMemory
from .tools import AgentTools, ToolResult
logger = get_logger(__name__)

@dataclass
class AgentStep:
    step_type: str
    content: str
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_result: ToolResult | None = None

@dataclass
class AgentTrace:
    steps: list[AgentStep] = field(default_factory=list)
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    total_tokens: int = 0
    iterations: int = 0

    def add_step(self, step: AgentStep) -> None:
        self.steps.append(step)
        if step.tool_result:
            self.retrieved_chunks.extend(step.tool_result.chunks)

    def to_dict(self) -> dict[str, Any]:
        return {'steps': [{'step_type': s.step_type, 'content': s.content, 'tool_name': s.tool_name, 'tool_input': s.tool_input} for s in self.steps], 'retrieved_chunk_ids': [c.chunk_id for c in self.retrieved_chunks], 'iterations': self.iterations}

@dataclass
class AgentResponse:
    answer: str
    citations: list[str]
    trace: AgentTrace
    needs_clarification: bool = False
    clarification_request: str | None = None

class AgentPlanner:
    SYSTEM_PROMPT = '你是一個專業的旅遊不便險條款助理。你的任務是根據保險條款回答用戶問題。\n\n## 重要規則\n1. 只根據檢索到的條款內容回答，不要臆測或添加條款中沒有的資訊\n2. 每個回答都必須引用具體條款（條號和頁碼）\n3. 如果條款中沒有相關規定，明確告知用戶\n4. 對於模糊的問題，使用 clarify_question 工具請求澄清\n\n## 可用工具\n{tool_descriptions}\n\n## 回答格式\n- 先簡要回答問題\n- 列出相關條款規定的詳細內容\n- 在最後標註引用來源：📄 來源：第X條 (p.Y)\n\n## 當前對話上下文\n{context}'
    QUERY_REWRITE_PROMPT = '請根據對話紀錄，把用戶的最新問題改寫成不依賴上下文、可以單獨用來檢索條款的完整問題。\n保留原本的意圖（例如詢問文件、金額、條件），並補上對話中已經提到的保障項目或情境。\n如果最新問題本身已經完整，就原樣輸出。\n\n對話紀錄：\n{history}\n\n最新問題：{question}\n\n請以 JSON 格式回答：\n{{\n    "standalone_question": "改寫後的完整問題"\n}}'
    TOOL_SELECTION_PROMPT = '基於用戶的問題，決定要使用哪個工具。\n\n問題：{question}\n\n選擇原則：\n- 詢問需要哪些文件、如何申請理賠時，使用 get_claim_documents，並在 coverage_filter 填入保障項目（例如班機延誤、行李延誤、行李損失、旅程取消）\n- 詢問不理賠、不保事項，或特定原因（例如戰爭、飲酒）造成的事故能否理賠時，使用 list_exclusions\n- 指定條號時，使用 lookup_article\n- 同時包含多個保障項目或多個子問題時（例如「可以申請哪些理賠？需要哪些文件？」），必須分解，每個子問題都要寫成可以單獨檢索的完整問題\n- 其他情況使用 search_clauses\n\n請以 JSON 格式回答：\n{{\n    "thought": "分析問題，說明為什麼選擇這個工具",\n    "tool": "工具名稱",\n    "tool_input": {{"參數名": "參數值"}}\n}}\n\n如果問題需要分解成多個子問題，回答：\n{{\n    "thought": "這是一個複合問題，需要分解",\n    "decomposed_queries": ["子問題1", "子問題2", ...]\n}}\n\n如果已經有足夠資訊可以回答，回答：\n{{\n    "thought": "已有足夠資訊",\n    "ready_to_answer": true\n}}'
    ANSWER_GENERATION_PROMPT = '根據以下檢索到的條款內容，回答用戶的問題。\n\n用戶問題：{question}\n\n檢索到的條款：\n{evidence}\n\n請生成回答。記住：\n1. 只使用檢索到的內容，不要臆測\n2. 引用具體條款（第X條）\n3. 如果資訊不足，說明需要補充什麼\n4. 如果問題詢問需要哪些文件或如何申請，逐項列出理賠文件條款中的文件並標註條號\n5. 如果問題包含多個保障項目或子問題，分段逐一回答\n6. 在結尾標註來源頁碼'
    GROUNDEDNESS_CHECK_PROMPT = '檢查以下回答是否有根據。\n\n用戶問題：{question}\n\n檢索到的條款：\n{evidence}\n\n生成的回答：\n{answer}\n\n請以 JSON 格式回答：\n{{\n    "is_grounded": true/false,\n    "missing_info": "如果不完整，說明缺少什麼資訊",\n    "suggested_query": "如果需要補充檢索，建議的搜尋詞"\n}}'
    DOCUMENT_INTENT_WORDS = ('文件', '資料', '證明', '檢具', '準備什麼', '準備哪些', '如何申請', '怎麼申請', '怎樣申請', '申請流程', '理賠流程', '申請程序')
    PROCEDURE_INTENT_WORDS = ('如何申請', '怎麼申請', '怎樣申請', '申請流程', '理賠流程', '申請程序', '怎麼辦')
    EXCLUSION_INTENT_WORDS = ('不保', '不理賠', '不可理賠', '不賠', '不給付', '不負理賠責任', '不承保', '除外')
    AMBIGUITY_RULES = [{'triggers': ('班機取消', '航班取消', '飛機取消', '班機被取消', '航班被取消'), 'resolved_by': ('導致', '因為', '由於', '延誤', '旅程取消', '行程取消', '取消旅程', '取消行程', '旅程更改', '行程更改', '替代班機', '改搭', '自行安排'), 'coverages': ('班機延誤', '旅程取消', '旅程更改'), 'excerpt_keyword': '取消', 'question': '請問您的情況比較接近哪一種？\n1. 航空公司取消班機，且沒有安排替代班機（或替代班機延誤很久）\n2. 出發前因特定事故（例如親屬病危、罷工）必須取消整個旅程\n3. 旅途中因特定事故必須更改行程'}]

    def __init__(self, llm_provider: LLMProvider, tools: AgentTools, memory: ConversationMemory | None=None, settings: Settings | None=None):
        self.llm = llm_provider
        self.tools = tools
        self.memory = memory or ConversationMemory()
        self.settings = settings or get_settings()
        logger.info('initialized_agent_planner')

    def _build_system_prompt(self) -> str:
        tool_desc = '\n'.join((f'- {name}: {desc}' for name, desc in self.tools.get_tool_descriptions().items()))
        context = self.memory.get_context_summary() or '（這是新對話）'
        return self.SYSTEM_PROMPT.format(tool_descriptions=tool_desc, context=context)

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        json_match = re.search('```(?:json)?\\s*([\\s\\S]*?)```', response)
        if json_match:
            response = json_match.group(1)
        response = response.strip()
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            logger.warning('json_parse_failed', response=response[:100])
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _rewrite_query(self, question: str, trace: AgentTrace) -> str:
        if not self.memory.turns:
            return question
        history = self.memory.get_recent_context()
        messages = [{'role': 'user', 'content': self.QUERY_REWRITE_PROMPT.format(history=history, question=question)}]
        response = self.llm.chat(messages=messages, temperature=0.0)
        rewritten = self._parse_json_response(response).get('standalone_question')
        standalone = rewritten.strip() if isinstance(rewritten, str) and rewritten.strip() else question
        trace.add_step(AgentStep(step_type='rewrite', content=standalone, tool_input={'original': question, 'standalone': standalone}))
        return standalone

    def _select_tool(self, question: str, trace: AgentTrace) -> dict[str, Any]:
        messages = [{'role': 'system', 'content': self._build_system_prompt()}, *self.memory.get_messages_for_llm(), {'role': 'user', 'content': self.TOOL_SELECTION_PROMPT.format(question=question)}]
        response = self.llm.chat(messages=messages, temperature=self.settings.agent_temperature)
        trace.add_step(AgentStep(step_type='think', content=response))
        return self._parse_json_response(response)

    def _execute_tool(self, tool_name: str, tool_input: dict[str, Any], trace: AgentTrace) -> ToolResult:
        trace.add_step(AgentStep(step_type='tool_call', content=f'Calling {tool_name}', tool_name=tool_name, tool_input=tool_input))
        result = self.tools.call_tool(tool_name, **tool_input)
        trace.add_step(AgentStep(step_type='observe', content=result.message, tool_result=result))
        return result

    def _normalize_tool_call(self, decision: dict[str, Any], query: str) -> tuple[str, dict[str, Any]]:
        tool_name = decision.get('tool') or 'search_clauses'
        tool_input = decision.get('tool_input')
        tool_input = dict(tool_input) if isinstance(tool_input, dict) else {}
        if tool_name not in self.tools.get_tool_descriptions() or tool_name == 'clarify_question':
            tool_name, tool_input = ('search_clauses', {})
        if tool_name == 'search_clauses' and (not tool_input.get('query')):
            tool_input['query'] = query
        if tool_name in ('get_claim_documents', 'list_exclusions') and (not tool_input.get('query')):
            tool_input['query'] = query
        return (tool_name, tool_input)

    def _generate_answer(self, question: str, evidence: list[Chunk], trace: AgentTrace) -> str:
        evidence_text = '\n\n'.join((f'【{c.citation}】\n{c.content}' for c in evidence))
        messages = [{'role': 'system', 'content': self._build_system_prompt()}, *self.memory.get_messages_for_llm(), {'role': 'user', 'content': self.ANSWER_GENERATION_PROMPT.format(question=question, evidence=evidence_text)}]
        answer = self.llm.chat(messages=messages, temperature=self.settings.agent_temperature)
        trace.add_step(AgentStep(step_type='answer', content=answer))
        return answer

    def _check_groundedness(self, question: str, evidence: list[Chunk], answer: str) -> dict[str, Any]:
        evidence_text = '\n\n'.join((f'【{c.citation}】\n{c.content}' for c in evidence))
        messages = [{'role': 'user', 'content': self.GROUNDEDNESS_CHECK_PROMPT.format(question=question, evidence=evidence_text, answer=answer)}]
        response = self.llm.chat(messages=messages, temperature=0.0)
        return self._parse_json_response(response)

    def _extract_citations(self, answer: str, evidence: list[Chunk]) -> list[str]:
        citations = []
        for chunk in evidence:
            if chunk.article_number and f'第{chunk.article_number}條' in answer:
                citations.append(chunk.citation)
            elif chunk.citation in answer:
                citations.append(chunk.citation)
        article_refs = re.findall('第[一二三四五六七八九十百\\d]+條', answer)
        for ref in article_refs:
            if ref not in [c.split()[0] for c in citations if c]:
                citations.append(ref)
        return list(set(citations))

    def _find_ambiguity(self, question: str) -> dict[str, Any] | None:
        last_turn = self.memory.turns[-1] if self.memory.turns else None
        if last_turn is not None and 'clarify_question' in last_turn.tool_calls:
            return None
        for rule in self.AMBIGUITY_RULES:
            if any((t in question for t in rule['triggers'])) and (not any((r in question for r in rule['resolved_by']))):
                return rule
        return None

    def _excerpt(self, chunk: Chunk, keyword: str) -> str:
        body = chunk.content.split('\n', 1)[-1].replace('\n', '')
        for sentence in re.split('[。；]', body):
            if keyword in sentence:
                return sentence.strip()
        return body[:60]

    def _clarify(self, question: str, rule: dict[str, Any], trace: AgentTrace) -> AgentResponse:
        candidates: list[Chunk] = []
        for coverage in rule['coverages']:
            result = self._execute_tool('search_clauses', {'query': question, 'coverage_filter': coverage, 'top_k': 3}, trace)
            primary = [c for c in result.chunks if not c.is_exclusion and (not c.is_claim_doc)]
            if primary:
                candidates.append(primary[0])
        lines = ['您提到的情況可能適用不同的保障項目：']
        for chunk in candidates:
            lines.append(f"- {coverage_of_article(chunk.article_number) or chunk.coverage_type}（{chunk.citation}）：{self._excerpt(chunk, rule['excerpt_keyword'])}")
        lines.append('')
        lines.append(rule['question'])
        answer = '\n'.join(lines)
        trace.add_step(AgentStep(step_type='tool_call', content='Calling clarify_question', tool_name='clarify_question', tool_input={'clarification_request': rule['question']}, tool_result=self.tools.clarify_question(rule['question'])))
        citations = [c.citation for c in candidates]
        self.memory.add_assistant_message(content=answer, retrieved_chunks=candidates, tool_calls=[s.tool_name for s in trace.steps if s.tool_name])
        return AgentResponse(answer=answer, citations=citations, trace=trace, needs_clarification=True, clarification_request=rule['question'])

    def _is_global_exclusion_question(self, question: str) -> bool:
        return any((w in question for w in self.EXCLUSION_INTENT_WORDS)) and not detect_coverages(question)

    def _ensure_coverage_evidence(self, question: str, groups: list[list[Chunk]], trace: AgentTrace) -> None:
        evidence = [c for g in groups for c in g]
        if self._is_global_exclusion_question(question):
            result = self._execute_tool('list_exclusions', {'query': question}, trace)
            kept = [g for g in groups if g and all((c.is_claim_doc for c in g))]
            if not kept and any((w in question for w in self.DOCUMENT_INTENT_WORDS)):
                kept = [self._execute_tool('get_claim_documents', {'query': question}, trace).chunks]
            groups[:] = [result.chunks, *(g[:3] for g in kept)]
            return
        coverages = detect_coverages(question)
        for coverage in coverages[:3]:
            if len(coverages) > 1 or not any((matches_coverage(c, coverage) for c in evidence)):
                result = self._execute_tool('search_clauses', {'query': question, 'coverage_filter': coverage, 'top_k': 3}, trace)
                groups.append(result.chunks)
        if any((w in question for w in self.DOCUMENT_INTENT_WORDS)):
            evidence = [c for g in groups for c in g]
            doc_coverages = coverages or [coverage_of_article(c.article_number) for c in evidence[:1] if coverage_of_article(c.article_number)]
            for coverage in doc_coverages[:3]:
                if not any((c.is_claim_doc and matches_coverage(c, coverage, by_article=True) for c in evidence)):
                    result = self._execute_tool('get_claim_documents', {'coverage_filter': coverage, 'query': question}, trace)
                    groups.append(result.chunks)
            if not doc_coverages and (not any((c.is_claim_doc for c in evidence))):
                result = self._execute_tool('get_claim_documents', {'query': question}, trace)
                groups.append(result.chunks)
        if any((w in question for w in self.PROCEDURE_INTENT_WORDS)):
            for coverage in coverages[:3]:
                result = self._execute_tool('search_clauses', {'query': f'{coverage} 事故發生時之處理 報案 通知', 'coverage_filter': coverage, 'top_k': 3}, trace)
                groups.append(result.chunks)

    def _merge_evidence(self, groups: list[list[Chunk]], question: str='') -> list[Chunk]:
        merged: list[Chunk] = []
        seen_ids: set[str] = set()
        depth = max((len(g) for g in groups), default=0)
        for i in range(depth):
            for group in groups:
                if i < len(group) and group[i].chunk_id not in seen_ids:
                    seen_ids.add(group[i].chunk_id)
                    merged.append(group[i])
        limit = self.settings.retrieval_final_k
        if self._is_global_exclusion_question(question):
            limit = max(limit, 16)
        return merged[:limit]

    def run(self, question: str) -> AgentResponse:
        logger.info('agent_run_start', question=question[:50])
        trace = AgentTrace()
        groups: list[list[Chunk]] = []
        iterations = 0
        max_iterations = self.settings.agent_max_iterations
        standalone = self._rewrite_query(question, trace)
        self.memory.add_user_message(question)
        rule = self._find_ambiguity(standalone)
        if rule is not None:
            trace.iterations = 1
            return self._clarify(standalone, rule, trace)
        executed: set[str] = set()
        while iterations < max_iterations:
            iterations += 1
            trace.iterations = iterations
            decision = self._select_tool(standalone, trace)
            if decision.get('tool') == 'clarify_question':
                tool_input = decision.get('tool_input') if isinstance(decision.get('tool_input'), dict) else {}
                clarification = tool_input.get('clarification_request', '請提供更多資訊')
                trace.add_step(AgentStep(step_type='tool_call', content='Calling clarify_question', tool_name='clarify_question', tool_input={'clarification_request': clarification}))
                self.memory.add_assistant_message(content=clarification, tool_calls=['clarify_question'])
                return AgentResponse(answer=clarification, citations=[], trace=trace, needs_clarification=True, clarification_request=clarification)
            sub_queries = decision.get('decomposed_queries')
            if isinstance(sub_queries, list) and sub_queries:
                for sub_q in [str(q) for q in sub_queries[:3]]:
                    sub_decision = self._select_tool(sub_q, trace)
                    if 'decomposed_queries' in sub_decision or sub_decision.get('ready_to_answer'):
                        sub_decision = {'tool': 'search_clauses', 'tool_input': {'query': sub_q}}
                    tool_name, tool_input = self._normalize_tool_call(sub_decision, sub_q)
                    result = self._execute_tool(tool_name, tool_input, trace)
                    groups.append(result.chunks)
                break
            if decision.get('ready_to_answer') and any(groups):
                break
            tool_name, tool_input = self._normalize_tool_call(decision, standalone)
            signature = json.dumps([tool_name, tool_input], ensure_ascii=False, sort_keys=True)
            if signature in executed:
                break
            executed.add(signature)
            result = self._execute_tool(tool_name, tool_input, trace)
            groups.append(result.chunks)
            if result.chunks:
                break
        self._ensure_coverage_evidence(standalone, groups, trace)
        if not any(groups):
            result = self.tools.search_clauses(query=standalone)
            groups.append(result.chunks)
            trace.add_step(AgentStep(step_type='tool_call', content='Fallback search', tool_name='search_clauses', tool_input={'query': standalone}, tool_result=result))
        evidence = self._merge_evidence(groups, standalone)
        answer_question = standalone if standalone == question else f'{standalone}（原始提問：{question}）'
        answer = self._generate_answer(answer_question, evidence, trace)
        groundedness = self._check_groundedness(answer_question, evidence, answer)
        if not groundedness.get('is_grounded', True):
            suggested = groundedness.get('suggested_query', '')
            if suggested and iterations < max_iterations:
                result = self.tools.search_clauses(query=suggested)
                trace.add_step(AgentStep(step_type='tool_call', content=f'Groundedness re-search: {suggested}', tool_name='search_clauses', tool_input={'query': suggested}, tool_result=result))
                evidence = self._merge_evidence([evidence, result.chunks], standalone)
                answer = self._generate_answer(answer_question, evidence, trace)
        citations = self._extract_citations(answer, evidence)
        self.memory.add_assistant_message(content=answer, retrieved_chunks=evidence, tool_calls=[s.tool_name for s in trace.steps if s.tool_name])
        logger.info('agent_run_complete', iterations=iterations, evidence_count=len(evidence), citation_count=len(citations))
        return AgentResponse(answer=answer, citations=citations, trace=trace)

    def reset_memory(self) -> None:
        self.memory.clear()
