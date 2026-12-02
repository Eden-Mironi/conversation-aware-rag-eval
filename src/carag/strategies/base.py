"""Abstract base class for all retrieval strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage


class RetrievalResult:
    """Holds the retrieval query that was actually used, plus retrieved docs."""

    def __init__(self, query: str, docs: list[Document]):
        self.query = query
        self.docs = docs
        self.chunk_ids: list[str] = [d.metadata.get("chunk_id", "") for d in docs]


class BaseStrategy(ABC):
    """
    Every strategy must implement `retrieve`.

    The pipeline calls it with:
      - history: list of (role, content) tuples — everything *before* the current turn
      - question: the raw user message for this turn
      - index: the FAISS retriever
      - llm: the shared chat model
      - k: number of docs to return
    """

    strategy_id: str = ""
    strategy_name: str = ""

    def __init__(self, k: int = 5, **kwargs):
        self.k = k

    @abstractmethod
    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        """Return a RetrievalResult for the current turn."""

    def build_generation_context(
        self,
        history: list[tuple[str, str]],
        question: str,
        docs: list[Document],
        llm: BaseChatModel,
    ) -> str:
        """
        Default: return the full conversation history as context.
        S5 overrides this to use summary memory.
        """
        return _format_history(history)


def _format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    lines = []
    for role, content in history:
        prefix = "User" if role == "human" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)
