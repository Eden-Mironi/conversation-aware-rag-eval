"""S2: Standalone query rewriting — LLM rewrites follow-up into a self-contained question."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel

from carag.strategies.base import BaseStrategy, RetrievalResult

REWRITE_SYSTEM = """You are a query rewriting assistant.
Given a conversation history and a follow-up question, rewrite the follow-up into a single,
self-contained question that can be understood without the conversation history.
Output ONLY the rewritten question, nothing else."""


def rewrite_query(history: list[tuple[str, str]], question: str, llm: BaseChatModel) -> str:
    if not history:
        return question
    history_text = "\n".join(
        f"{'User' if r == 'human' else 'Assistant'}: {c}" for r, c in history
    )
    messages = [
        SystemMessage(content=REWRITE_SYSTEM),
        HumanMessage(
            content=f"Conversation history:\n{history_text}\n\nFollow-up question: {question}\n\nRewritten question:"
        ),
    ]
    result = llm.invoke(messages)
    return result.content.strip()


class S2StandaloneRewrite(BaseStrategy):
    strategy_id = "S2"
    strategy_name = "standalone_rewrite"

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        rewritten = rewrite_query(history, question, llm)
        docs = index.similarity_search(rewritten, k=self.k)
        return RetrievalResult(query=rewritten, docs=docs)
