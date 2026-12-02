"""S0: Baseline — retrieve with the latest user message only."""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel

from carag.strategies.base import BaseStrategy, RetrievalResult


class S0LastQuestion(BaseStrategy):
    strategy_id = "S0"
    strategy_name = "last_question_only"

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        docs = index.similarity_search(question, k=self.k)
        return RetrievalResult(query=question, docs=docs)
