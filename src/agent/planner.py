"""Agent planner implementing the agentic RAG loop.

Design Decision:
- ReAct-style agent with explicit reasoning steps
- Supports query decomposition for complex questions
- Self-checks groundedness of answers
- Re-retrieves if evidence is insufficient
- Exposes full execution trace for debugging/demo

Agent Loop:
1. Analyze question → decide if decomposition needed
2. Select appropriate tool(s)
3. Execute tool(s) and collect evidence
4. Check if evidence is sufficient
5. Generate answer with citations OR re-retrieve
6. Self-check groundedness
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings, get_settings
from src.ingestion import Chunk
from src.llm import LLMProvider
from src.utils import get_logger

from .memory import ConversationMemory
from .tools import AgentTools, ToolResult

logger = get_logger(__name__)


@dataclass
class AgentStep:
    """A single step in the agent's reasoning."""

    step_type: str  # "think", "tool_call", "observe", "answer"
    content: str
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_result: ToolResult | None = None


@dataclass
class AgentTrace:
    """Full execution trace for transparency."""

    steps: list[AgentStep] = field(default_factory=list)
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    total_tokens: int = 0
    iterations: int = 0

    def add_step(self, step: AgentStep) -> None:
        """Add a step to the trace."""
        self.steps.append(step)
        if step.tool_result:
            self.retrieved_chunks.extend(step.tool_result.chunks)

    def to_dict(self) -> dict[str, Any]:
        """Convert trace to dictionary."""
        return {
            "steps": [
                {
                    "step_type": s.step_type,
                    "content": s.content,
                    "tool_name": s.tool_name,
                    "tool_input": s.tool_input,
                }
                for s in self.steps
            ],
            "retrieved_chunk_ids": [c.chunk_id for c in self.retrieved_chunks],
            "iterations": self.iterations,
        }


@dataclass
class AgentResponse:
    """Final response from the agent."""

    answer: str
    citations: list[str]
    trace: AgentTrace
    needs_clarification: bool = False
    clarification_request: str | None = None


class AgentPlanner:
    """ReAct-style agent for insurance policy Q&A.

    Design Decisions:
    - Explicit reasoning before each action
    - Query decomposition for multi-part questions
    - Tool selection based on question analysis
    - Self-verification of answer groundedness
    - Configurable max iterations to prevent infinite loops
    """

    SYSTEM_PROMPT = """你是一個專業的旅遊不便險條款助理。你的任務是根據保險條款回答用戶問題。

## 重要規則
1. 只根據檢索到的條款內容回答，不要臆測或添加條款中沒有的資訊
2. 每個回答都必須引用具體條款（條號和頁碼）
3. 如果條款中沒有相關規定，明確告知用戶
4. 對於模糊的問題，使用 clarify_question 工具請求澄清

## 可用工具
{tool_descriptions}

## 回答格式
- 先簡要回答問題
- 列出相關條款規定的詳細內容
- 在最後標註引用來源：📄 來源：第X條 (p.Y)

## 當前對話上下文
{context}"""

    TOOL_SELECTION_PROMPT = """基於用戶的問題，決定要使用哪個工具。

問題：{question}

請以 JSON 格式回答：
{{
    "thought": "分析問題，說明為什麼選擇這個工具",
    "tool": "工具名稱",
    "tool_input": {{"參數名": "參數值"}}
}}

如果問題需要分解成多個子問題，回答：
{{
    "thought": "這是一個複合問題，需要分解",
    "decomposed_queries": ["子問題1", "子問題2", ...]
}}

如果已經有足夠資訊可以回答，回答：
{{
    "thought": "已有足夠資訊",
    "ready_to_answer": true
}}"""

    ANSWER_GENERATION_PROMPT = """根據以下檢索到的條款內容，回答用戶的問題。

用戶問題：{question}

檢索到的條款：
{evidence}

請生成回答。記住：
1. 只使用檢索到的內容，不要臆測
2. 引用具體條款（第X條）
3. 如果資訊不足，說明需要補充什麼
4. 在結尾標註來源頁碼"""

    GROUNDEDNESS_CHECK_PROMPT = """檢查以下回答是否有根據。

用戶問題：{question}

檢索到的條款：
{evidence}

生成的回答：
{answer}

請以 JSON 格式回答：
{{
    "is_grounded": true/false,
    "missing_info": "如果不完整，說明缺少什麼資訊",
    "suggested_query": "如果需要補充檢索，建議的搜尋詞"
}}"""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tools: AgentTools,
        memory: ConversationMemory | None = None,
        settings: Settings | None = None,
    ):
        """Initialize agent planner.

        Args:
            llm_provider: LLM provider for reasoning
            tools: Agent tools for retrieval
            memory: Conversation memory (created if None)
            settings: Configuration settings
        """
        self.llm = llm_provider
        self.tools = tools
        self.memory = memory or ConversationMemory()
        self.settings = settings or get_settings()
        logger.info("initialized_agent_planner")

    def _build_system_prompt(self) -> str:
        """Build system prompt with tool descriptions and context."""
        tool_desc = "\n".join(
            f"- {name}: {desc}"
            for name, desc in self.tools.get_tool_descriptions().items()
        )
        context = self.memory.get_context_summary() or "（這是新對話）"
        return self.SYSTEM_PROMPT.format(
            tool_descriptions=tool_desc,
            context=context,
        )

    def _parse_json_response(self, response: str) -> dict[str, Any]:
        """Parse JSON from LLM response, handling markdown code blocks."""
        # Try to extract JSON from markdown code block
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response)
        if json_match:
            response = json_match.group(1)

        # Clean up response
        response = response.strip()

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            logger.warning("json_parse_failed", response=response[:100])
            return {}

    def _select_tool(self, question: str, trace: AgentTrace) -> dict[str, Any]:
        """Decide which tool to use for the question."""
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            *self.memory.get_messages_for_llm(),
            {"role": "user", "content": self.TOOL_SELECTION_PROMPT.format(question=question)},
        ]

        response = self.llm.chat(
            messages=messages,
            temperature=self.settings.agent_temperature,
        )

        trace.add_step(
            AgentStep(step_type="think", content=response)
        )

        return self._parse_json_response(response)

    def _execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        trace: AgentTrace,
    ) -> ToolResult:
        """Execute a tool and record the result."""
        trace.add_step(
            AgentStep(
                step_type="tool_call",
                content=f"Calling {tool_name}",
                tool_name=tool_name,
                tool_input=tool_input,
            )
        )

        result = self.tools.call_tool(tool_name, **tool_input)

        trace.add_step(
            AgentStep(
                step_type="observe",
                content=result.message,
                tool_result=result,
            )
        )

        return result

    def _generate_answer(
        self,
        question: str,
        evidence: list[Chunk],
        trace: AgentTrace,
    ) -> str:
        """Generate answer from collected evidence."""
        evidence_text = "\n\n".join(
            f"【{c.citation}】\n{c.content}"
            for c in evidence
        )

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            *self.memory.get_messages_for_llm(),
            {
                "role": "user",
                "content": self.ANSWER_GENERATION_PROMPT.format(
                    question=question,
                    evidence=evidence_text,
                ),
            },
        ]

        answer = self.llm.chat(
            messages=messages,
            temperature=self.settings.agent_temperature,
        )

        trace.add_step(
            AgentStep(step_type="answer", content=answer)
        )

        return answer

    def _check_groundedness(
        self,
        question: str,
        evidence: list[Chunk],
        answer: str,
    ) -> dict[str, Any]:
        """Check if the answer is grounded in evidence."""
        evidence_text = "\n\n".join(
            f"【{c.citation}】\n{c.content}"
            for c in evidence
        )

        messages = [
            {
                "role": "user",
                "content": self.GROUNDEDNESS_CHECK_PROMPT.format(
                    question=question,
                    evidence=evidence_text,
                    answer=answer,
                ),
            },
        ]

        response = self.llm.chat(
            messages=messages,
            temperature=0.0,  # Deterministic for checking
        )

        return self._parse_json_response(response)

    def _extract_citations(self, answer: str, evidence: list[Chunk]) -> list[str]:
        """Extract citation strings from answer and evidence."""
        citations = []
        for chunk in evidence:
            if chunk.article_number and f"第{chunk.article_number}條" in answer:
                citations.append(chunk.citation)
            elif chunk.citation in answer:
                citations.append(chunk.citation)

        # Also extract any article references in the answer
        article_refs = re.findall(r"第[一二三四五六七八九十百\d]+條", answer)
        for ref in article_refs:
            if ref not in [c.split()[0] for c in citations if c]:
                citations.append(ref)

        return list(set(citations))

    def run(self, question: str) -> AgentResponse:
        """Run the agent loop to answer a question.

        Args:
            question: User's question

        Returns:
            AgentResponse with answer, citations, and trace
        """
        logger.info("agent_run_start", question=question[:50])
        trace = AgentTrace()
        evidence: list[Chunk] = []
        iterations = 0
        max_iterations = self.settings.agent_max_iterations

        # Add user message to memory
        self.memory.add_user_message(question)

        while iterations < max_iterations:
            iterations += 1
            trace.iterations = iterations

            # Step 1: Decide what to do
            decision = self._select_tool(question, trace)

            # Check for clarification needed
            if decision.get("tool") == "clarify_question":
                clarification = decision.get("tool_input", {}).get(
                    "clarification_request", "請提供更多資訊"
                )
                return AgentResponse(
                    answer=clarification,
                    citations=[],
                    trace=trace,
                    needs_clarification=True,
                    clarification_request=clarification,
                )

            # Check for query decomposition
            if "decomposed_queries" in decision:
                # Handle multi-part question
                sub_queries = decision["decomposed_queries"]
                for sub_q in sub_queries[:3]:  # Limit sub-queries
                    result = self.tools.search_clauses(query=sub_q, top_k=3)
                    evidence.extend(result.chunks)
                    trace.add_step(
                        AgentStep(
                            step_type="tool_call",
                            content=f"Sub-query: {sub_q}",
                            tool_name="search_clauses",
                            tool_input={"query": sub_q},
                            tool_result=result,
                        )
                    )
                continue

            # Check if ready to answer
            if decision.get("ready_to_answer"):
                break

            # Step 2: Execute selected tool
            tool_name = decision.get("tool", "search_clauses")
            tool_input = decision.get("tool_input", {"query": question})

            result = self._execute_tool(tool_name, tool_input, trace)
            evidence.extend(result.chunks)

            # Check if we have enough evidence
            if len(evidence) >= 3:
                break

        # Step 3: Generate answer
        if not evidence:
            # No evidence found - search with original question
            result = self.tools.search_clauses(query=question, top_k=5)
            evidence = result.chunks
            trace.add_step(
                AgentStep(
                    step_type="tool_call",
                    content="Fallback search",
                    tool_name="search_clauses",
                    tool_input={"query": question},
                    tool_result=result,
                )
            )

        # Deduplicate evidence
        seen_ids = set()
        unique_evidence = []
        for chunk in evidence:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                unique_evidence.append(chunk)
        evidence = unique_evidence[:10]  # Limit evidence

        answer = self._generate_answer(question, evidence, trace)

        # Step 4: Check groundedness (optional re-retrieval)
        groundedness = self._check_groundedness(question, evidence, answer)

        if not groundedness.get("is_grounded", True):
            suggested = groundedness.get("suggested_query", "")
            if suggested and iterations < max_iterations:
                # Re-retrieve with suggested query
                result = self.tools.search_clauses(query=suggested, top_k=3)
                evidence.extend(result.chunks)
                answer = self._generate_answer(question, evidence, trace)

        # Extract citations
        citations = self._extract_citations(answer, evidence)

        # Update memory
        self.memory.add_assistant_message(
            content=answer,
            retrieved_chunks=evidence,
            tool_calls=[s.tool_name for s in trace.steps if s.tool_name],
        )

        logger.info(
            "agent_run_complete",
            iterations=iterations,
            evidence_count=len(evidence),
            citation_count=len(citations),
        )

        return AgentResponse(
            answer=answer,
            citations=citations,
            trace=trace,
        )

    def reset_memory(self) -> None:
        """Reset conversation memory for new session."""
        self.memory.clear()
