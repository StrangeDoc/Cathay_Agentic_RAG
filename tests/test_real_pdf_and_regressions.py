import pytest
from pathlib import Path
from src.config import Settings
from src.ingestion import InsuranceDocumentChunker
from src.ingestion.chunker import detect_coverages, matches_coverage, normalize_coverage
from src.ingestion.pdf_parser import strip_page_footer
from src.llm.mock import MockLLMProvider
from src.retrieval import HybridRetriever
from src.retrieval.vector_store import VectorStoreRetriever
from src.agent import AgentPlanner, AgentTools, ConversationMemory
PDF_PATH = Path(__file__).resolve().parents[1] / 'data' / '海外旅行不便險條款-2.pdf'
requires_pdf = pytest.mark.skipif(not PDF_PATH.exists(), reason='policy PDF not available')
CROSS_REFERENCE_SAMPLE = '第一章 共同條款\n第一條 保險契約之構成\n本保險契約之條款均為契約之一部分。\n第二條 承保範圍\n但第一條第一項第二款不在此限。\n第一條第一項所列事故不在此限。\n依民法第二十條至二十四條規定及相關法令定之。\n第三條 理賠文件\n被保險人向本公司申請理賠時，應檢具下列文件：\n一、理賠申請書。\n二、因第二條第一項第一款所列事故申請理賠者：向警方報案證明。\n'

class TestChunkerRegressions:

    def test_cross_references_do_not_create_chunks(self):
        chunks = InsuranceDocumentChunker().chunk_text(CROSS_REFERENCE_SAMPLE)
        assert [c.article_number for c in chunks] == [1, 2, 3]
        assert len({c.chunk_id for c in chunks}) == 3

    def test_cross_references_stay_inside_their_article(self):
        chunks = InsuranceDocumentChunker().chunk_text(CROSS_REFERENCE_SAMPLE)
        assert '第一條第一項所列事故不在此限' in chunks[1].content
        assert '第二十條至二十四條' in chunks[1].content
        assert '向警方報案證明' in chunks[2].content
        assert chunks[2].is_claim_doc

    def test_strip_page_footer(self):
        assert strip_page_footer('條文內容\n37') == '條文內容'
        assert strip_page_footer('條文內容\n第三條 用詞') == '條文內容\n第三條 用詞'
        assert strip_page_footer('一、理賠申請書。') == '一、理賠申請書。'

class TestCoverageHelpers:

    def test_detect_coverages(self):
        assert detect_coverages('什麼情況下可以申請旅遊延誤賠償？') == ['班機延誤']
        assert detect_coverages('如果班機延誤且行李未送達，可以申請哪些理賠？') == ['班機延誤', '行李延誤']
        assert detect_coverages('行李遺失後應該如何申請理賠？') == ['行李損失']
        assert detect_coverages('行李延誤要多久才賠？') == ['行李延誤']
        assert detect_coverages('那需要準備哪些文件？') == []

    def test_normalize_coverage(self):
        assert normalize_coverage('行李遺失') == '行李損失'
        assert normalize_coverage('班機延誤') == '班機延誤'
        assert normalize_coverage(None) is None

    def test_claim_doc_matches_coverage_by_article(self, sample_chunks):
        claim_doc = next((c for c in sample_chunks if c.is_claim_doc))
        assert matches_coverage(claim_doc, '班機延誤', by_article=True)
        assert not matches_coverage(claim_doc, '班機延誤')

class TestVectorIndexCompatibility:

    def test_index_from_other_embedding_model_is_ignored(self, tmp_path, sample_chunks):
        store = VectorStoreRetriever(llm_provider=MockLLMProvider(), persist_dir=tmp_path)
        store.index(sample_chunks)
        assert VectorStoreRetriever(llm_provider=MockLLMProvider(), persist_dir=tmp_path).chunks

        class OtherProvider(MockLLMProvider):
            embedding_id = 'local:other-model'
        assert VectorStoreRetriever(llm_provider=OtherProvider(), persist_dir=tmp_path).chunks == []

@requires_pdf
class TestRealPolicyPdf:

    @pytest.fixture(scope='class')
    def chunks(self):
        return InsuranceDocumentChunker(PDF_PATH).chunk_from_pdf()

    @pytest.fixture
    def real_agent(self, chunks, tmp_path):
        settings = Settings(use_mock_llm=True, data_dir=tmp_path, vector_store_dir=tmp_path / 'vectorstore', bm25_index_path=tmp_path / 'bm25_index.pkl')
        llm = MockLLMProvider()
        retriever = HybridRetriever(llm_provider=llm, chunks=chunks, settings=settings)
        return AgentPlanner(llm, AgentTools(retriever), ConversationMemory(), settings)

    def test_one_chunk_per_article(self, chunks):
        assert len(chunks) == 82
        assert len({c.chunk_id for c in chunks}) == len(chunks)
        assert [c.article_number for c in chunks] == list(range(1, 83))

    def test_page_footers_removed(self, chunks):
        article_36 = next((c for c in chunks if c.article_number == 36))
        assert not article_36.content.rstrip().endswith('45')

    def test_claim_document_article_is_complete(self, chunks):
        article_43 = next((c for c in chunks if c.article_number == 43))
        assert article_43.is_claim_doc
        assert '理賠申請書' in article_43.content
        assert '向警方報案證明' in article_43.content
        assert '事故與' in article_43.content

    def test_follow_up_is_rewritten_and_cites_claim_documents(self, real_agent):
        first = real_agent.run('什麼情況下可以申請旅遊延誤賠償？')
        assert 30 in {c.article_number for c in first.trace.retrieved_chunks}
        follow_up = real_agent.run('那需要準備哪些文件？')
        rewrites = [s for s in follow_up.trace.steps if s.step_type == 'rewrite']
        assert rewrites and '班機延誤' in rewrites[0].content
        calls = [s for s in follow_up.trace.steps if s.step_type == 'tool_call']
        assert any((s.tool_name == 'get_claim_documents' and (s.tool_input or {}).get('coverage_filter') == '班機延誤' for s in calls))
        assert 32 in {c.article_number for c in follow_up.trace.retrieved_chunks}
        assert any(('第32條' in c for c in follow_up.citations))

    def test_compound_question_retrieves_each_coverage_and_documents(self, real_agent):
        response = real_agent.run('如果班機延誤且行李未送達，可以申請哪些理賠？需要準備哪些文件？')
        articles = {c.article_number for c in real_agent.memory.turns[-1].retrieved_chunks}
        assert {30, 32, 36, 38} <= articles
        tool_calls = [s for s in response.trace.steps if s.step_type == 'tool_call']
        assert len(tool_calls) >= 2

    def test_baggage_loss_procedure_and_documents(self, real_agent):
        real_agent.run('行李遺失後應該如何申請理賠？')
        articles = {c.article_number for c in real_agent.memory.turns[-1].retrieved_chunks}
        assert {39, 42, 43} <= articles

    def test_flight_cancellation_asks_for_clarification_with_related_coverages(self, real_agent):
        response = real_agent.run('我的班機取消了，可以申請理賠嗎？')
        assert response.needs_clarification
        assert 'clarify_question' in [s.tool_name for s in response.trace.steps]
        cited = {c.split()[0] for c in response.citations}
        assert {'第30條', '第27條'} <= cited

    def test_unscoped_exclusions_cover_each_inconvenience_coverage(self, real_agent):
        result = real_agent.tools.list_exclusions(query='哪些原因屬於不可理賠範圍？')
        articles = [c.article_number for c in result.chunks]
        assert articles == [4, 23, 28, 31, 34, 37, 40, 41, 46]
        assert {4, 23, 31, 34, 40, 41, 46} <= set(articles)
        assert not {55, 58, 63, 71, 79} & set(articles)

    def test_unscoped_exclusion_question_keeps_those_articles_in_context(self, real_agent):
        real_agent.run('哪些原因屬於不可理賠範圍？')
        articles = {c.article_number for c in real_agent.memory.turns[-1].retrieved_chunks}
        assert {4, 23, 31, 34, 40, 41, 46} <= articles

    def test_clarification_is_not_repeated(self, real_agent):
        real_agent.run('我的班機取消了，可以申請理賠嗎？')
        response = real_agent.run('航空公司取消班機，也沒有安排替代班機')
        assert not response.needs_clarification

    def test_named_rider_exclusions_are_included(self, real_agent):
        car = [c.article_number for c in real_agent.tools.list_exclusions(query='租車事故哪些不保？').chunks]
        assert 63 in car and 4 in car
        assert not {55, 58, 68, 71, 79} & set(car)
        assistance = [c.article_number for c in real_agent.tools.list_exclusions(query='急難救助有哪些除外事項？').chunks]
        assert 79 in assistance

    def test_policy_wording_triggers_exclusion_path(self, real_agent):
        response = real_agent.run('什麼情況下保險公司不負理賠責任？')
        assert 'list_exclusions' in [s.tool_name for s in response.trace.steps]
        assert 4 in {c.article_number for c in real_agent.memory.turns[-1].retrieved_chunks}

    def test_exclusions_with_documents_keep_claim_documents(self, real_agent):
        real_agent.run('哪些情況不理賠？需要準備哪些文件？')
        evidence = real_agent.memory.turns[-1].retrieved_chunks
        assert {4, 23, 28, 31, 34, 37, 40, 41, 46} <= {c.article_number for c in evidence}
        assert any((c.is_claim_doc for c in evidence))
