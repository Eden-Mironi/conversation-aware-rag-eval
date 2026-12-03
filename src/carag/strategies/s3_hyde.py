"""S3: Rewrite + HyDE — generate a hypothetical answer, retrieve with that."""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from carag.strategies.base import BaseStrategy, RetrievalResult
from carag.strategies.s2_rewrite import rewrite_query

HYDE_SYSTEM = """You are a helpful assistant answering questions about web accessibility standards.
Given a question, write a short, plausible answer (2-4 sentences) as if you found it in
the WCAG documentation. This hypothetical answer will be used to search a document index,
so make it dense with relevant terminology."""


def generate_hypothetical_answer(question: str, llm: BaseChatModel) -> str:
    messages = [
        SystemMessage(content=HYDE_SYSTEM),
        HumanMessage(content=f"Question: {question}\n\nHypothetical answer:"),
    ]
    result = llm.invoke(messages)
    return result.content.strip()


class S3RewriteHyDE(BaseStrategy):
    strategy_id = "S3"
    strategy_name = "rewrite_hyde"

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        rewritten = rewrite_query(history, question, llm)
        hypothetical = generate_hypothetical_answer(rewritten, llm)
        # Retrieve using the hypothetical answer (richer vocabulary than query alone)
        docs = index.similarity_search(hypothetical, k=self.k)
        return RetrievalResult(query=hypothetical, docs=docs)
