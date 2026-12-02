"""S4: Rewrite + multi-query with reciprocal rank fusion."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from carag.strategies.base import BaseStrategy, RetrievalResult
from carag.strategies.s2_rewrite import rewrite_query

PARAPHRASE_SYSTEM = """You are a query expansion assistant.
Given a question about web accessibility standards, generate {n} different paraphrases of it.
Each paraphrase should use different wording but ask the same thing.
Output ONLY the paraphrases, one per line, with no numbering or preamble."""


def generate_paraphrases(question: str, llm: BaseChatModel, n: int = 3) -> list[str]:
    messages = [
        SystemMessage(content=PARAPHRASE_SYSTEM.format(n=n)),
        HumanMessage(content=f"Question: {question}"),
    ]
    result = llm.invoke(messages)
    lines = [l.strip() for l in result.content.strip().split("\n") if l.strip()]
    return lines[:n]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int = 60
) -> list[Document]:
    """Fuse multiple ranked document lists using RRF (k=60 is the standard default)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            doc_map[chunk_id] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[cid] for cid in sorted_ids]


class S4RewriteMultiQuery(BaseStrategy):
    strategy_id = "S4"
    strategy_name = "rewrite_multi_query"

    def __init__(self, k: int = 5, n_paraphrases: int = 3, **kwargs):
        super().__init__(k=k)
        self.n_paraphrases = n_paraphrases

    def retrieve(
        self,
        history: list[tuple[str, str]],
        question: str,
        index: FAISS,
        llm: BaseChatModel,
    ) -> RetrievalResult:
        rewritten = rewrite_query(history, question, llm)
        paraphrases = generate_paraphrases(rewritten, llm, n=self.n_paraphrases)
        all_queries = [rewritten] + paraphrases

        # Retrieve top-k for each query variant
        ranked_lists = [
            index.similarity_search(q, k=self.k) for q in all_queries
        ]

        fused = reciprocal_rank_fusion(ranked_lists)[: self.k]
        return RetrievalResult(query=rewritten, docs=fused)
