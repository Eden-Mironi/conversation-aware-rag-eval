"""Core RAG pipeline: retrieve → generate for one turn, given history."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from carag.strategies.base import BaseStrategy, RetrievalResult

GENERATION_SYSTEM = """You are a helpful assistant that answers questions about web accessibility standards.

RULES:
1. Answer ONLY using the information in the provided context passages below.
2. If the context does not contain enough information to answer the question, say:
   "I don't have enough information in the provided context to answer that question."
3. Cite your sources by referring to the section titles or URLs from the context.
4. Be concise and accurate.

Context:
{context}"""


@dataclass
class TurnResult:
    question: str
    retrieval: RetrievalResult
    answer: str
    history_context: str


def format_docs(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        title = doc.metadata.get("section_title", "")
        url = doc.metadata.get("url", "")
        header = f"[{i}] {title}" + (f" ({url})" if url else "")
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


def run_turn(
    history: list[tuple[str, str]],
    question: str,
    strategy: BaseStrategy,
    index: FAISS,
    llm: BaseChatModel,
) -> TurnResult:
    """
    Execute one conversation turn.

    Args:
        history: list of (role, content) pairs — everything before this turn.
                 role is 'human' or 'assistant'.
        question: the user's message for this turn.
        strategy: the retrieval strategy to use.
        index: the FAISS vector store.
        llm: the chat model.

    Returns:
        TurnResult with the retrieval result and generated answer.
    """
    retrieval = strategy.retrieve(history, question, index, llm)
    history_context = strategy.build_generation_context(history, question, retrieval.docs, llm)
    context_text = format_docs(retrieval.docs)

    if history_context:
        full_context = f"Previous conversation:\n{history_context}\n\n---\n\n{context_text}"
    else:
        full_context = context_text

    messages = [
        SystemMessage(content=GENERATION_SYSTEM.format(context=full_context)),
        HumanMessage(content=question),
    ]
    response = llm.invoke(messages)
    answer = response.content.strip()

    return TurnResult(
        question=question,
        retrieval=retrieval,
        answer=answer,
        history_context=history_context,
    )


def run_conversation(
    conversation: list[str],
    strategy: BaseStrategy,
    index: FAISS,
    llm: BaseChatModel,
) -> list[TurnResult]:
    """Run a full multi-turn conversation."""
    history: list[tuple[str, str]] = []
    results = []
    for question in conversation:
        result = run_turn(history, question, strategy, index, llm)
        results.append(result)
        history.append(("human", question))
        history.append(("assistant", result.answer))
    return results
