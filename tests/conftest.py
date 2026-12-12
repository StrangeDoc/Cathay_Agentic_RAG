"""Pytest configuration and fixtures.

All tests use the MockLLMProvider so they can run without API keys.
"""

import pytest
from pathlib import Path

from src.config import Settings
from src.ingestion import Chunk, InsuranceDocumentChunker
from src.llm.mock import MockLLMProvider
from src.retrieval import HybridRetriever
from src.agent import AgentTools, AgentPlanner, ConversationMemory


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    """Get a mock LLM provider."""
    return MockLLMProvider()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Get test settings with temporary directories."""
    settings = Settings(
        use_mock_llm=True,
        data_dir=tmp_path / "data",
        vector_store_dir=tmp_path / "vectorstore",
        bm25_index_path=tmp_path / "bm25_index.pkl",
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Get sample chunks for testing."""
    return [
        Chunk(
            chunk_id="article_30",
            content="""第三十條 班機延誤保險承保範圍
被保險人於本保險契約保險期間內，以乘客身分所搭乘之定期航班較預定出發時間延誤
四小時以上者，本公司依本保險契約約定之保險金額給付保險金。
對於班機延誤之理賠金額，每滿四小時給付金額及每次事故最高給付金額本公司以本保
險單所載保險金額給付保險金，保險期間內以給付二次事故為限。""",
            article_number=30,
            article_title="班機延誤保險承保範圍",
            chapter="個人海外旅行不便保險",
            chapter_number=3,
            coverage_type="班機延誤",
            pages=[9],
            is_exclusion=False,
            is_claim_doc=False,
        ),
        Chunk(
            chunk_id="article_31",
            content="""第三十一條 班機延誤保險特別不保事項
對於下列事項，本公司不負理賠責任：
一、被保險人因本身事由而未搭乘預定之班機或錯過轉接班機。
二、要保人或被保險人向本公司申請訂立保險契約時，已宣布或已發生罷工或工運活動。
三、被保險人抵達機場時，已逾其預定搭乘班機辦理登機之時間。""",
            article_number=31,
            article_title="班機延誤保險特別不保事項",
            chapter="個人海外旅行不便保險",
            chapter_number=3,
            coverage_type="不保事項",
            pages=[9],
            is_exclusion=True,
            is_claim_doc=False,
        ),
        Chunk(
            chunk_id="article_32",
            content="""第三十二條 班機延誤保險理賠文件
被保險人向本公司申請理賠時，應檢具下列文件：
一、理賠申請書。
二、機票及登機證或航空業者出具之搭機證明。
三、航空業者所出具載有班機延誤期間之證明。""",
            article_number=32,
            article_title="班機延誤保險理賠文件",
            chapter="個人海外旅行不便保險",
            chapter_number=3,
            coverage_type="理賠文件",
            pages=[9],
            is_exclusion=False,
            is_claim_doc=True,
        ),
        Chunk(
            chunk_id="article_39",
            content="""第三十九條 行李損失保險承保範圍
被保險人於海外旅行期間內，因下列事故致其所擁有且置於行李箱、手提箱或類似容器內
之個人物品遭受毀損或滅失，本公司依本保險契約約定之保險金額給付保險金：
一、竊盜、強盜與搶奪。
二、交由所搭乘之公共交通工具業者託運且領有託運行李領取單之隨行託運行李，因該公
共交通工具業者處理失當所致之毀損、滅失或遺失。""",
            article_number=39,
            article_title="行李損失保險承保範圍",
            chapter="個人海外旅行不便保險",
            chapter_number=3,
            coverage_type="行李損失",
            pages=[10],
            is_exclusion=False,
            is_claim_doc=False,
        ),
        Chunk(
            chunk_id="article_4",
            content="""第四條 共同不保事項
被保險人直接或間接因下列事項所致之損失或所負之責任，本公司不負理賠責任：
一、被保險人犯罪行為。
二、被保險人故意行為。
三、被保險人違反任何政府或法令之規定。
七、因戰爭、類似戰爭行為（不論宣戰與否）、外敵入侵、恐怖主義者之行為所致者。""",
            article_number=4,
            article_title="共同不保事項",
            chapter="共同條款",
            chapter_number=1,
            coverage_type="不保事項",
            pages=[3],
            is_exclusion=True,
            is_claim_doc=False,
        ),
    ]


@pytest.fixture
def retriever(mock_llm: MockLLMProvider, sample_chunks: list[Chunk], test_settings: Settings) -> HybridRetriever:
    """Get a retriever with sample chunks indexed."""
    retriever = HybridRetriever(
        llm_provider=mock_llm,
        chunks=sample_chunks,
        settings=test_settings,
    )
    return retriever


@pytest.fixture
def agent_tools(retriever: HybridRetriever) -> AgentTools:
    """Get agent tools."""
    return AgentTools(retriever)


@pytest.fixture
def agent(mock_llm: MockLLMProvider, agent_tools: AgentTools, test_settings: Settings) -> AgentPlanner:
    """Get a fully configured agent."""
    memory = ConversationMemory()
    return AgentPlanner(
        llm_provider=mock_llm,
        tools=agent_tools,
        memory=memory,
        settings=test_settings,
    )
