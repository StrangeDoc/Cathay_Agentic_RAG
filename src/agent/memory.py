"""Conversation memory for multi-turn dialogue.

Design Decision:
- Maintains conversation history for context
- Supports summarization for long conversations
- Tracks retrieved chunks to avoid redundant citations
"""

from dataclasses import dataclass, field
from datetime import datetime

from src.ingestion import Chunk
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class Turn:
    """A single conversation turn."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


class ConversationMemory:
    """Manages conversation history for multi-turn dialogue.

    Design Decisions:
    - Sliding window for recent turns
    - Tracks all retrieved chunks to avoid redundant retrieval
    - Provides context summary for long conversations
    """

    def __init__(self, max_turns: int = 10):
        """Initialize conversation memory.

        Args:
            max_turns: Maximum number of turns to keep in full detail
        """
        self.max_turns = max_turns
        self.turns: list[Turn] = []
        self.all_retrieved_chunks: dict[str, Chunk] = {}
        logger.info("initialized_memory", max_turns=max_turns)

    def add_user_message(self, content: str) -> None:
        """Add a user message to history.

        Args:
            content: User's message text
        """
        self.turns.append(Turn(role="user", content=content))
        self._trim_history()

    def add_assistant_message(
        self,
        content: str,
        retrieved_chunks: list[Chunk] | None = None,
        tool_calls: list[str] | None = None,
    ) -> None:
        """Add an assistant message to history.

        Args:
            content: Assistant's response text
            retrieved_chunks: Chunks used to generate response
            tool_calls: Tools called during response generation
        """
        chunks = retrieved_chunks or []
        tools = tool_calls or []

        # Track all retrieved chunks
        for chunk in chunks:
            self.all_retrieved_chunks[chunk.chunk_id] = chunk

        self.turns.append(
            Turn(
                role="assistant",
                content=content,
                retrieved_chunks=chunks,
                tool_calls=tools,
            )
        )
        self._trim_history()

    def _trim_history(self) -> None:
        """Trim history to max_turns, keeping most recent."""
        if len(self.turns) > self.max_turns * 2:
            # Keep first turn (may have important context) and recent turns
            self.turns = self.turns[:1] + self.turns[-(self.max_turns * 2 - 1) :]

    def get_messages_for_llm(self) -> list[dict[str, str]]:
        """Get conversation history formatted for LLM.

        Returns:
            List of message dicts with 'role' and 'content' keys
        """
        messages = []
        for turn in self.turns:
            messages.append({"role": turn.role, "content": turn.content})
        return messages

    def get_context_summary(self) -> str:
        """Get a summary of conversation context.

        Returns:
            Summary string for context injection
        """
        if not self.turns:
            return ""

        summary_parts = []

        # Count topics discussed
        coverage_types = set()
        article_numbers = set()

        for turn in self.turns:
            for chunk in turn.retrieved_chunks:
                if chunk.coverage_type:
                    coverage_types.add(chunk.coverage_type)
                if chunk.article_number:
                    article_numbers.add(chunk.article_number)

        if coverage_types:
            summary_parts.append(f"已討論的保障項目：{', '.join(coverage_types)}")
        if article_numbers:
            articles_str = ", ".join(f"第{n}條" for n in sorted(article_numbers))
            summary_parts.append(f"已引用的條款：{articles_str}")

        return "\n".join(summary_parts)

    def get_recent_context(self, n_turns: int = 3) -> str:
        """Get recent conversation context as text.

        Args:
            n_turns: Number of recent turns to include

        Returns:
            Formatted context string
        """
        recent = self.turns[-n_turns * 2 :] if len(self.turns) > n_turns * 2 else self.turns
        lines = []
        for turn in recent:
            role_label = "用戶" if turn.role == "user" else "助理"
            lines.append(f"{role_label}: {turn.content[:200]}...")
        return "\n".join(lines)

    def has_discussed_topic(self, coverage_type: str) -> bool:
        """Check if a coverage type has been discussed.

        Args:
            coverage_type: Coverage type to check

        Returns:
            True if topic was discussed
        """
        for turn in self.turns:
            for chunk in turn.retrieved_chunks:
                if chunk.coverage_type == coverage_type:
                    return True
        return False

    def get_chunk_if_retrieved(self, chunk_id: str) -> Chunk | None:
        """Get a previously retrieved chunk by ID.

        Args:
            chunk_id: Chunk identifier

        Returns:
            Chunk if previously retrieved, None otherwise
        """
        return self.all_retrieved_chunks.get(chunk_id)

    def clear(self) -> None:
        """Clear conversation history."""
        self.turns.clear()
        self.all_retrieved_chunks.clear()
        logger.info("memory_cleared")

    @property
    def turn_count(self) -> int:
        """Get number of turns in history."""
        return len(self.turns)
