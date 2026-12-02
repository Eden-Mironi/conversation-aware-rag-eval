"""S1: Naive concatenation — retrieve with full history joined as one query."""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel

from carag.strategies.base import BaseStrategy, RetrievalResult


class S1Concatenation(BaseStrategy):
    strategy_id = "S1"
    strategy_name = "naive_concatenation"

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        # Join all human turns + current question into one query string
        human_turns = [content for role, content in history if role == "human"]
        query = " ".join(human_turns + [question])
        docs = index.similarity_search(query, k=self.k)
        return RetrievalResult(query=query, docs=docs)
