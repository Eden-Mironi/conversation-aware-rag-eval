"""S5: Best retrieval + summary memory for generation context."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from carag.strategies.base import BaseStrategy, RetrievalResult, _format_history
from carag.strategies.s2_rewrite import rewrite_query

SUMMARIZE_SYSTEM = """You are a conversation summarizer.
Summarize the conversation below in {max_tokens} tokens or fewer.
Capture the main topics, key facts mentioned, and what the user is trying to understand.
Be dense and factual — this summary will replace the full history in a retrieval-augmented system."""

# S5's retrieval strategy is set after phase 5 stats reveal the winner.
# The default is S2 (standalone rewrite); update configs/strategies.yaml after stats.
_WINNER_RETRIEVAL = "S2"


def _get_winner_retriever():
    """Import the winning retrieval strategy lazily to avoid circular imports."""
    from carag.strategies import STRATEGY_REGISTRY

    # Read winner from config if set
    from carag.config import get_strategies_config

    cfg = get_strategies_config().get("S5", {})
    retriever_type = cfg.get("retriever_type", _WINNER_RETRIEVAL)
    if retriever_type == "__winner__":
        retriever_type = _WINNER_RETRIEVAL
    return STRATEGY_REGISTRY.get(retriever_type, STRATEGY_REGISTRY["S2"])


def summarize_history(
    history: list[tuple[str, str]], llm: BaseChatModel, max_tokens: int = 300
) -> str:
    if not history:
        return ""
    history_text = _format_history(history)
    messages = [
        SystemMessage(content=SUMMARIZE_SYSTEM.format(max_tokens=max_tokens)),
        HumanMessage(content=history_text),
    ]
    result = llm.invoke(messages)
    return result.content.strip()


class S5SummaryMemory(BaseStrategy):
    """
    Uses the winning S0–S4 retrieval strategy, but replaces the full history
    in the generation prompt with: summary of older turns + last 2 turns verbatim.
    """

    strategy_id = "S5"
    strategy_name = "best_retrieval_summary_memory"

    def __init__(self, k: int = 5, summary_max_tokens: int = 300, recent_turns_kept: int = 2, **kwargs):
        super().__init__(k=k)
        self.summary_max_tokens = summary_max_tokens
        self.recent_turns_kept = recent_turns_kept
        # Delegate retrieval to the winner strategy
        winner_cls = _get_winner_retriever()
        self._retriever = winner_cls(k=k)

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        return self._retriever.retrieve(history, question, index, llm)

    def build_generation_context(
        self,
        history: list[tuple[str, str]],
        question: str,
        docs: list[Document],
        llm: BaseChatModel,
    ) -> str:
        """Return: summary of old turns + last N turns verbatim."""
        if len(history) <= self.recent_turns_kept:
            return _format_history(history)

        older = history[: -self.recent_turns_kept]
        recent = history[-self.recent_turns_kept :]

        summary = summarize_history(older, llm, max_tokens=self.summary_max_tokens)
        recent_text = _format_history(recent)

        parts = []
        if summary:
            parts.append(f"[Conversation summary]\n{summary}")
        if recent_text:
            parts.append(f"[Recent turns]\n{recent_text}")
        return "\n\n".join(parts)
