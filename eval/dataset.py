"""Evaluation dataset with test questions and expected outcomes.

This module defines test cases covering:
1. The 5 given test questions from the assignment
2. Additional scenarios to demonstrate agent capabilities
3. Expected article references and coverage types
"""

from dataclasses import dataclass, field


@dataclass
class TestCase:
    """A single evaluation test case."""

    id: str
    question: str
    category: str  # e.g., "flight_delay", "baggage", "exclusion", "multi_turn"
    expected_articles: list[int]  # Expected article numbers in response
    expected_coverage_types: list[str]  # Expected coverage types
    expected_tool: str | None = None  # Expected tool to be called
    is_multi_turn: bool = False
    follow_up_questions: list[str] = field(default_factory=list)
    notes: str = ""


# =============================================================================
# Test Dataset
# =============================================================================

EVAL_DATASET: list[TestCase] = [
    # -------------------------------------------------------------------------
    # Given Test Questions (Q1-Q5)
    # -------------------------------------------------------------------------
    TestCase(
        id="Q1",
        question="什麼情況下可以申請旅遊延誤賠償？",
        category="flight_delay",
        expected_articles=[30],
        expected_coverage_types=["班機延誤"],
        expected_tool="search_clauses",
        notes="班機延誤保險承保範圍 - 延誤四小時以上",
    ),
    TestCase(
        id="Q2",
        question="行李遺失後應該如何申請理賠？",
        category="baggage_loss",
        expected_articles=[39, 42, 43],
        expected_coverage_types=["行李損失"],
        expected_tool="search_clauses",
        notes="行李損失保險 - 包含承保範圍、事故處理、理賠文件",
    ),
    TestCase(
        id="Q3",
        question="哪些原因屬於不可理賠範圍？",
        category="exclusion",
        expected_articles=[4, 23, 31, 34, 40, 41, 46],  # Various exclusion articles
        expected_coverage_types=["不保事項"],
        expected_tool="list_exclusions",
        notes="共同不保事項及各項特別不保事項",
    ),
    TestCase(
        id="Q4",
        question="如果班機延誤且行李未送達，可以申請哪些理賠？需要準備哪些文件？",
        category="multi_coverage",
        expected_articles=[30, 32, 36, 38],
        expected_coverage_types=["班機延誤", "行李延誤"],
        expected_tool="search_clauses",
        notes="複合問題 - 需要查詢班機延誤和行李延誤兩種保障",
    ),
    TestCase(
        id="Q5",
        question="我的班機取消了，可以申請理賠嗎？",
        category="ambiguous",
        expected_articles=[30, 27],  # Could be flight delay or trip cancellation
        expected_coverage_types=["班機延誤", "旅程取消"],
        expected_tool="clarify_question",  # Should ask for clarification
        notes="模糊問題 - 班機取消可能適用班機延誤或旅程取消保險",
    ),
    # -------------------------------------------------------------------------
    # Additional Test Scenarios
    # -------------------------------------------------------------------------
    TestCase(
        id="A1",
        question="班機延誤多久才能申請理賠？",
        category="flight_delay",
        expected_articles=[30],
        expected_coverage_types=["班機延誤"],
        expected_tool="search_clauses",
        notes="具體時間要求 - 四小時",
    ),
    TestCase(
        id="A2",
        question="第三十條的內容是什麼？",
        category="article_lookup",
        expected_articles=[30],
        expected_coverage_types=["班機延誤"],
        expected_tool="lookup_article",
        notes="直接條號查詢",
    ),
    TestCase(
        id="A3",
        question="行李延誤和行李遺失有什麼不同？",
        category="comparison",
        expected_articles=[36, 39],
        expected_coverage_types=["行李延誤", "行李損失"],
        expected_tool="search_clauses",
        notes="比較兩種保障的差異",
    ),
    TestCase(
        id="A4",
        question="如果我在國外食物中毒，保險有保嗎？",
        category="compensation",
        expected_articles=[52, 53],
        expected_coverage_types=["個人海外旅行補償"],
        expected_tool="search_clauses",
        notes="食品中毒保險",
    ),
    TestCase(
        id="A5",
        question="旅程取消保險需要什麼文件？",
        category="claim_documents",
        expected_articles=[29],
        expected_coverage_types=["旅程取消"],
        expected_tool="get_claim_documents",
        notes="旅程取消理賠文件",
    ),
    TestCase(
        id="A6",
        question="喝酒後發生事故，保險會理賠嗎？",
        category="exclusion",
        expected_articles=[4, 79],
        expected_coverage_types=["不保事項"],
        expected_tool="list_exclusions",
        notes="酒後行為屬於不保事項",
    ),
    TestCase(
        id="A7",
        question="現金被偷了怎麼辦？",
        category="cash_theft",
        expected_articles=[54, 55, 56],
        expected_coverage_types=["個人海外旅行補償"],
        expected_tool="search_clauses",
        notes="現金竊盜保險",
    ),
    TestCase(
        id="A8",
        question="護照遺失可以申請理賠嗎？需要什麼文件？",
        category="travel_document",
        expected_articles=[45, 46, 47],
        expected_coverage_types=["旅行文件損失"],
        expected_tool="search_clauses",
        notes="旅行文件損失保險",
    ),
    # -------------------------------------------------------------------------
    # Multi-turn Conversation Tests
    # -------------------------------------------------------------------------
    TestCase(
        id="M1",
        question="班機延誤可以申請理賠嗎？",
        category="multi_turn",
        expected_articles=[30],
        expected_coverage_types=["班機延誤"],
        is_multi_turn=True,
        follow_up_questions=[
            "需要準備什麼文件？",
            "最高可以賠多少？",
        ],
        notes="多輪對話 - 班機延誤相關問題",
    ),
    TestCase(
        id="M2",
        question="行李被偷了怎麼辦？",
        category="multi_turn",
        expected_articles=[39, 42],
        expected_coverage_types=["行李損失"],
        is_multi_turn=True,
        follow_up_questions=[
            "要在24小時內報案嗎？",
            "手機被偷也算嗎？",
        ],
        notes="多輪對話 - 行李損失相關問題",
    ),
    # -------------------------------------------------------------------------
    # Edge Cases and Out-of-Scope
    # -------------------------------------------------------------------------
    TestCase(
        id="E1",
        question="這個保險保醫療費用嗎？",
        category="out_of_scope",
        expected_articles=[],  # Not covered in this policy type
        expected_coverage_types=[],
        notes="超出條款範圍 - 此為旅遊不便險，非醫療險",
    ),
    TestCase(
        id="E2",
        question="戰爭導致的班機取消可以理賠嗎？",
        category="exclusion_edge",
        expected_articles=[4],
        expected_coverage_types=["不保事項"],
        notes="邊界案例 - 戰爭屬於共同不保事項",
    ),
]


def get_eval_dataset() -> list[TestCase]:
    """Get the full evaluation dataset."""
    return EVAL_DATASET.copy()


def get_test_case(test_id: str) -> TestCase | None:
    """Get a specific test case by ID."""
    for tc in EVAL_DATASET:
        if tc.id == test_id:
            return tc
    return None


def get_test_cases_by_category(category: str) -> list[TestCase]:
    """Get all test cases in a category."""
    return [tc for tc in EVAL_DATASET if tc.category == category]
