import json
from src.agent import AgentPlanner, AgentTools
from src.llm.mock import MockLLMProvider

def _route(question: str) -> dict:
    prompt = AgentPlanner.TOOL_SELECTION_PROMPT.format(question=question)
    return json.loads(MockLLMProvider().chat([{'role': 'user', 'content': prompt}]))

def _rewrite(history: str, question: str) -> str:
    prompt = AgentPlanner.QUERY_REWRITE_PROMPT.format(history=history, question=question)
    return json.loads(MockLLMProvider().chat([{'role': 'user', 'content': prompt}]))['standalone_question']

class TestMockRouting:

    def test_exclusion_question_routes_to_list_exclusions(self):
        out = _route('哪些原因屬於不可理賠範圍？')
        assert out['tool'] == 'list_exclusions'

    def test_article_question_routes_to_lookup_with_number(self):
        out = _route('第三十條的內容是什麼？')
        assert out['tool'] == 'lookup_article'
        assert out['tool_input'] == {'article_number': 30}

    def test_document_question_routes_to_claim_documents_with_coverage(self):
        out = _route('班機延誤需要準備哪些文件？')
        assert out['tool'] == 'get_claim_documents'
        assert out['tool_input']['coverage_filter'] == '班機延誤'

    def test_compound_question_is_decomposed_into_standalone_parts(self):
        out = _route('如果班機延誤且行李未送達，可以申請哪些理賠？需要準備哪些文件？')
        assert len(out['decomposed_queries']) == 2
        assert '班機延誤' in out['decomposed_queries'][1]
        assert '行李延誤' in out['decomposed_queries'][1]

    def test_general_question_uses_question_not_prompt(self):
        out = _route('班機延誤多久才能申請理賠？')
        assert out['tool'] == 'search_clauses'
        assert out['tool_input'] == {'query': '班機延誤多久才能申請理賠？'}

    def test_rewrite_adds_topic_from_history(self):
        history = '用戶: 什麼情況下可以申請旅遊延誤賠償？...\n助理: 根據第30條...'
        assert _rewrite(history, '那需要準備哪些文件？') == '班機延誤需要準備哪些文件？'

    def test_rewrite_keeps_complete_question(self):
        history = '用戶: 什麼情況下可以申請旅遊延誤賠償？...'
        assert _rewrite(history, '行李遺失要準備什麼？') == '行李遺失要準備什麼？'

    def test_answer_is_built_from_evidence(self):
        prompt = AgentPlanner.ANSWER_GENERATION_PROMPT.format(question='班機延誤需要哪些文件？', evidence='【第32條 班機延誤保險理賠文件 (p.8)】\n第三十二條 班機延誤保險理賠文件\n被保險人向本公司申請理賠時，應檢具下列文件：')
        answer = MockLLMProvider().chat([{'role': 'user', 'content': prompt}])
        assert '第32條 (p.8)' in answer
        assert '第30條' not in answer

class TestToolArguments:

    def test_unexpected_arguments_are_dropped(self, agent_tools: AgentTools):
        result = agent_tools.call_tool('get_claim_documents', query='班機延誤文件', unknown='x')
        assert result.success
        assert all((c.is_claim_doc for c in result.chunks))

    def test_claim_documents_filtered_by_coverage(self, agent_tools: AgentTools):
        result = agent_tools.get_claim_documents(coverage_filter='班機延誤')
        assert [c.article_number for c in result.chunks] == [32]

    def test_claim_documents_coverage_inferred_from_query(self, agent_tools: AgentTools):
        result = agent_tools.get_claim_documents(query='班機延誤要準備什麼文件')
        assert [c.article_number for c in result.chunks] == [32]

    def test_lookup_article_accepts_string_number(self, agent_tools: AgentTools):
        result = agent_tools.call_tool('lookup_article', article_number='30')
        assert result.success

class TestMultiTurnWithMock:

    def test_follow_up_retrieves_claim_documents(self, agent: AgentPlanner):
        agent.run('班機延誤可以理賠嗎？')
        response = agent.run('那需要準備哪些文件？')
        rewrite = [s for s in response.trace.steps if s.step_type == 'rewrite']
        assert rewrite and rewrite[0].content.startswith('班機延誤')
        assert 32 in {c.article_number for c in response.trace.retrieved_chunks}
        assert any(('第32條' in c for c in response.citations))

    def test_first_turn_has_no_rewrite(self, agent: AgentPlanner):
        response = agent.run('班機延誤可以理賠嗎？')
        assert not [s for s in response.trace.steps if s.step_type == 'rewrite']

    def test_clarification_is_stored_in_memory(self, agent: AgentPlanner):
        response = agent.run('我的班機取消了，可以申請理賠嗎？')
        assert response.needs_clarification
        assert agent.memory.turn_count == 2
        assert 'clarify_question' in agent.memory.turns[-1].tool_calls
