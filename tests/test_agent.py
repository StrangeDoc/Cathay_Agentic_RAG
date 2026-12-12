"""Tests for the agent system."""

import pytest

from src.agent import AgentPlanner, AgentTools, ConversationMemory


class TestAgentTools:
    """Tests for agent tools."""

    def test_search_clauses(self, agent_tools: AgentTools):
        result = agent_tools.search_clauses("班機延誤", top_k=3)

        assert result.success
        assert result.tool_name == "search_clauses"
        assert len(result.chunks) > 0

    def test_lookup_article_exists(self, agent_tools: AgentTools):
        result = agent_tools.lookup_article(30)

        assert result.success
        assert result.tool_name == "lookup_article"
        assert len(result.chunks) == 1
        assert result.chunks[0].article_number == 30

    def test_lookup_article_not_found(self, agent_tools: AgentTools):
        result = agent_tools.lookup_article(999)

        assert not result.success
        assert len(result.chunks) == 0

    def test_list_exclusions(self, agent_tools: AgentTools):
        result = agent_tools.list_exclusions()

        assert result.tool_name == "list_exclusions"
        for chunk in result.chunks:
            assert chunk.is_exclusion

    def test_get_claim_documents(self, agent_tools: AgentTools):
        result = agent_tools.get_claim_documents()

        assert result.tool_name == "get_claim_documents"
        # Should find claim document articles if any exist in sample

    def test_clarify_question(self, agent_tools: AgentTools):
        result = agent_tools.clarify_question("請問您指的是班機取消還是班機延誤？")

        assert result.success
        assert result.tool_name == "clarify_question"
        assert result.metadata.get("needs_clarification") is True

    def test_call_unknown_tool(self, agent_tools: AgentTools):
        result = agent_tools.call_tool("unknown_tool", query="test")

        assert not result.success
        assert "未知" in result.message


class TestConversationMemory:
    """Tests for conversation memory."""

    def test_add_messages(self):
        memory = ConversationMemory()

        memory.add_user_message("What is flight delay coverage?")
        memory.add_assistant_message("Flight delay coverage...")

        assert memory.turn_count == 2
        messages = memory.get_messages_for_llm()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_clear_memory(self):
        memory = ConversationMemory()
        memory.add_user_message("Test")
        memory.add_assistant_message("Response")

        memory.clear()

        assert memory.turn_count == 0

    def test_track_retrieved_chunks(self, sample_chunks):
        memory = ConversationMemory()

        memory.add_assistant_message(
            "Response",
            retrieved_chunks=sample_chunks[:2],
        )

        assert len(memory.all_retrieved_chunks) == 2

    def test_has_discussed_topic(self, sample_chunks):
        memory = ConversationMemory()

        # Add a chunk with coverage type
        flight_delay_chunk = sample_chunks[0]  # article_30 is flight delay
        memory.add_assistant_message("Response", retrieved_chunks=[flight_delay_chunk])

        assert memory.has_discussed_topic("班機延誤")
        assert not memory.has_discussed_topic("行李損失")


class TestAgentPlanner:
    """Tests for the agent planner."""

    def test_run_simple_question(self, agent: AgentPlanner):
        response = agent.run("班機延誤保險的承保範圍是什麼？")

        assert response.answer
        assert response.trace
        assert response.trace.iterations > 0

    def test_response_has_trace(self, agent: AgentPlanner):
        response = agent.run("什麼是不保事項？")

        assert response.trace.steps
        step_types = [s.step_type for s in response.trace.steps]
        assert "think" in step_types or "tool_call" in step_types

    def test_reset_memory(self, agent: AgentPlanner):
        agent.run("First question")
        assert agent.memory.turn_count > 0

        agent.reset_memory()
        assert agent.memory.turn_count == 0

    def test_multi_turn_conversation(self, agent: AgentPlanner):
        # First turn
        response1 = agent.run("班機延誤可以理賠嗎？")
        assert response1.answer

        # Second turn (should have context)
        response2 = agent.run("需要什麼文件？")
        assert response2.answer

        # Memory should track both turns
        assert agent.memory.turn_count >= 2


class TestAgentToolRouting:
    """Tests for agent tool selection logic."""

    def test_exclusion_query_routing(self, agent: AgentPlanner):
        """Exclusion queries should trigger list_exclusions tool."""
        response = agent.run("哪些情況不理賠？")

        tool_names = [s.tool_name for s in response.trace.steps if s.tool_name]
        # Should use list_exclusions or search_clauses with exclusion filter
        assert "list_exclusions" in tool_names or "search_clauses" in tool_names

    def test_article_lookup_routing(self, agent: AgentPlanner):
        """Direct article queries should use lookup_article."""
        response = agent.run("第三十條的內容是什麼？")

        tool_names = [s.tool_name for s in response.trace.steps if s.tool_name]
        # Should attempt to look up specific article
        assert "lookup_article" in tool_names or "search_clauses" in tool_names

    def test_claim_document_routing(self, agent: AgentPlanner):
        """Claim document queries should use get_claim_documents."""
        response = agent.run("理賠需要什麼文件？")

        tool_names = [s.tool_name for s in response.trace.steps if s.tool_name]
        assert "get_claim_documents" in tool_names or "search_clauses" in tool_names
