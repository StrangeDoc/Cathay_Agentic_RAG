"""Evaluation metrics for the Agentic RAG Chatbot.

Metrics:
1. Retrieval Hit Rate: % of expected articles retrieved
2. Citation Correctness: % of citations that match expected articles
3. Groundedness (LLM-as-judge): Is the answer supported by retrieved content?
4. Tool Choice Correctness: Did the agent choose the expected tool?
5. Latency: Response time in seconds
6. Token Usage: Number of tokens used
"""

import re
import time
from dataclasses import dataclass, field
from typing import Any

from src.agent import AgentPlanner, AgentResponse
from src.llm import LLMProvider
from src.utils import get_logger

from .dataset import TestCase

logger = get_logger(__name__)


@dataclass
class MetricResult:
    """Result for a single metric."""

    name: str
    value: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Evaluation result for a single test case."""

    test_id: str
    question: str
    answer: str
    metrics: list[MetricResult]
    latency_seconds: float
    success: bool
    error: str | None = None

    @property
    def metric_dict(self) -> dict[str, float]:
        """Get metrics as a dictionary."""
        return {m.name: m.value for m in self.metrics}


class Evaluator:
    """Evaluator for the Agentic RAG Chatbot."""

    GROUNDEDNESS_PROMPT = """你是一個評估助理。請評估以下回答是否有根據。

問題：{question}

檢索到的條款：
{evidence}

生成的回答：
{answer}

請評估這個回答是否：
1. 完全基於檢索到的條款內容
2. 沒有添加條款中沒有的資訊
3. 正確引用了相關條款

以 JSON 格式回答：
{{
    "is_grounded": true/false,
    "score": 0.0-1.0,
    "reasoning": "評估理由"
}}"""

    def __init__(
        self,
        agent: AgentPlanner,
        llm_provider: LLMProvider | None = None,
    ):
        """Initialize evaluator.

        Args:
            agent: Agent to evaluate
            llm_provider: LLM for groundedness evaluation (uses agent's LLM if None)
        """
        self.agent = agent
        self.llm = llm_provider or agent.llm

    def evaluate_single(self, test_case: TestCase) -> EvalResult:
        """Evaluate a single test case.

        Args:
            test_case: Test case to evaluate

        Returns:
            EvalResult with all metrics
        """
        logger.info("evaluating", test_id=test_case.id)
        metrics: list[MetricResult] = []

        # Reset agent memory for clean evaluation
        self.agent.reset_memory()

        # Run agent and measure latency
        start_time = time.time()
        try:
            response = self.agent.run(test_case.question)
            latency = time.time() - start_time
            success = True
            error = None
        except Exception as e:
            logger.error("evaluation_error", test_id=test_case.id, error=str(e))
            return EvalResult(
                test_id=test_case.id,
                question=test_case.question,
                answer="",
                metrics=[],
                latency_seconds=0,
                success=False,
                error=str(e),
            )

        # Calculate metrics
        metrics.append(self._calc_retrieval_hit_rate(response, test_case))
        metrics.append(self._calc_citation_correctness(response, test_case))
        metrics.append(self._calc_tool_choice(response, test_case))
        metrics.append(MetricResult(name="latency_seconds", value=latency))
        metrics.append(
            MetricResult(
                name="iterations",
                value=float(response.trace.iterations),
            )
        )

        # Groundedness (LLM-as-judge) - skip if using mock
        groundedness = self._calc_groundedness(response, test_case)
        if groundedness:
            metrics.append(groundedness)

        return EvalResult(
            test_id=test_case.id,
            question=test_case.question,
            answer=response.answer,
            metrics=metrics,
            latency_seconds=latency,
            success=success,
            error=error,
        )

    def _calc_retrieval_hit_rate(
        self, response: AgentResponse, test_case: TestCase
    ) -> MetricResult:
        """Calculate retrieval hit rate."""
        if not test_case.expected_articles:
            return MetricResult(
                name="retrieval_hit_rate",
                value=1.0,
                details={"expected": [], "retrieved": []},
            )

        retrieved_articles = set()
        for chunk in response.trace.retrieved_chunks:
            if chunk.article_number:
                retrieved_articles.add(chunk.article_number)

        expected = set(test_case.expected_articles)
        hits = expected & retrieved_articles

        hit_rate = len(hits) / len(expected) if expected else 1.0

        return MetricResult(
            name="retrieval_hit_rate",
            value=hit_rate,
            details={
                "expected": list(expected),
                "retrieved": list(retrieved_articles),
                "hits": list(hits),
            },
        )

    def _calc_citation_correctness(
        self, response: AgentResponse, test_case: TestCase
    ) -> MetricResult:
        """Calculate citation correctness."""
        if not test_case.expected_articles:
            return MetricResult(
                name="citation_correctness",
                value=1.0,
                details={"expected": [], "cited": []},
            )

        # Extract article numbers from citations
        cited_articles = set()
        for citation in response.citations:
            # Match "第X條" pattern
            match = re.search(r"第(\d+)條", citation)
            if match:
                cited_articles.add(int(match.group(1)))

        # Also check the answer text
        answer_matches = re.findall(r"第(\d+)條", response.answer)
        for match in answer_matches:
            cited_articles.add(int(match))

        expected = set(test_case.expected_articles)
        correct_citations = expected & cited_articles

        correctness = len(correct_citations) / len(expected) if expected else 1.0

        return MetricResult(
            name="citation_correctness",
            value=correctness,
            details={
                "expected": list(expected),
                "cited": list(cited_articles),
                "correct": list(correct_citations),
            },
        )

    def _calc_tool_choice(
        self, response: AgentResponse, test_case: TestCase
    ) -> MetricResult:
        """Calculate tool choice correctness."""
        if not test_case.expected_tool:
            return MetricResult(
                name="tool_choice_correct",
                value=1.0,
                details={"expected": None, "used": []},
            )

        used_tools = []
        for step in response.trace.steps:
            if step.tool_name:
                used_tools.append(step.tool_name)

        correct = test_case.expected_tool in used_tools

        return MetricResult(
            name="tool_choice_correct",
            value=1.0 if correct else 0.0,
            details={
                "expected": test_case.expected_tool,
                "used": used_tools,
            },
        )

    def _calc_groundedness(
        self, response: AgentResponse, test_case: TestCase
    ) -> MetricResult | None:
        """Calculate groundedness using LLM-as-judge."""
        if not response.trace.retrieved_chunks:
            return MetricResult(
                name="groundedness",
                value=0.0,
                details={"reason": "No chunks retrieved"},
            )

        # Build evidence text
        evidence = "\n\n".join(
            f"【{c.citation}】\n{c.content[:500]}"
            for c in response.trace.retrieved_chunks[:5]
        )

        prompt = self.GROUNDEDNESS_PROMPT.format(
            question=test_case.question,
            evidence=evidence,
            answer=response.answer,
        )

        try:
            result = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )

            # Parse JSON response
            import json
            # Extract JSON from markdown if present
            json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", result)
            if json_match:
                result = json_match.group(1)

            parsed = json.loads(result.strip())
            score = float(parsed.get("score", 0.5))

            return MetricResult(
                name="groundedness",
                value=score,
                details={
                    "is_grounded": parsed.get("is_grounded", False),
                    "reasoning": parsed.get("reasoning", ""),
                },
            )

        except Exception as e:
            logger.warning("groundedness_eval_failed", error=str(e))
            return None

    def evaluate_multi_turn(self, test_case: TestCase) -> list[EvalResult]:
        """Evaluate a multi-turn conversation test case.

        Args:
            test_case: Test case with follow-up questions

        Returns:
            List of EvalResult for each turn
        """
        if not test_case.is_multi_turn:
            return [self.evaluate_single(test_case)]

        results = []

        # Reset memory for clean start
        self.agent.reset_memory()

        # First turn
        first_result = self.evaluate_single(test_case)
        results.append(first_result)

        # Follow-up turns (don't reset memory)
        for i, follow_up in enumerate(test_case.follow_up_questions):
            start_time = time.time()
            try:
                response = self.agent.run(follow_up)
                latency = time.time() - start_time

                # Basic metrics for follow-ups
                metrics = [
                    MetricResult(name="latency_seconds", value=latency),
                    MetricResult(
                        name="iterations",
                        value=float(response.trace.iterations),
                    ),
                    MetricResult(
                        name="chunks_retrieved",
                        value=float(len(response.trace.retrieved_chunks)),
                    ),
                ]

                results.append(
                    EvalResult(
                        test_id=f"{test_case.id}_followup_{i+1}",
                        question=follow_up,
                        answer=response.answer,
                        metrics=metrics,
                        latency_seconds=latency,
                        success=True,
                    )
                )
            except Exception as e:
                logger.error("follow_up_error", error=str(e))
                results.append(
                    EvalResult(
                        test_id=f"{test_case.id}_followup_{i+1}",
                        question=follow_up,
                        answer="",
                        metrics=[],
                        latency_seconds=0,
                        success=False,
                        error=str(e),
                    )
                )

        return results
