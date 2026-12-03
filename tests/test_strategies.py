"""Unit tests for all S0–S5 strategies (mocked LLMs, no API calls)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from carag.strategies import (
    S0LastQuestion,
    S1Concatenation,
    S2StandaloneRewrite,
    S3RewriteHyDE,
    S4RewriteMultiQuery,
    S5SummaryMemory,
    get_strategy,
)


class TestS0LastQuestion:
    def test_retrieve_uses_question_only(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S0LastQuestion(k=2)
        history = [("human", "What is WCAG?"), ("assistant", "WCAG is a standard.")]
        result = s.retrieve(history, "Tell me about images", index, mock_llm)
        index.similarity_search.assert_called_once_with("Tell me about images", k=2)
        assert result.query == "Tell me about images"
        assert len(result.docs) == 2

    def test_retrieve_no_history(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S0LastQuestion(k=2)
        result = s.retrieve([], "What is alt text?", index, mock_llm)
        assert result.query == "What is alt text?"


class TestS1Concatenation:
    def test_retrieve_joins_human_turns(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S1Concatenation(k=2)
        history = [
            ("human", "What is WCAG?"),
            ("assistant", "It is a standard."),
            ("human", "What level is required?"),
        ]
        result = s.retrieve(history, "What about images?", index, mock_llm)
        query = result.query
        assert "What is WCAG?" in query
        assert "What level is required?" in query
        assert "What about images?" in query

    def test_retrieve_no_history(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S1Concatenation(k=2)
        result = s.retrieve([], "What is alt text?", index, mock_llm)
        assert result.query == "What is alt text?"


class TestS2StandaloneRewrite:
    def test_retrieve_calls_llm_for_rewrite(self, mock_llm, mock_index, sample_history):
        index, docs = mock_index
        mock_llm.invoke.return_value = AIMessage(
            content="What are the requirements for image alt text in WCAG 2.1?"
        )
        s = S2StandaloneRewrite(k=2)
        result = s.retrieve(sample_history, "What about images?", index, mock_llm)
        assert mock_llm.invoke.called
        assert result.query == "What are the requirements for image alt text in WCAG 2.1?"

    def test_retrieve_no_history_skips_rewrite(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S2StandaloneRewrite(k=2)
        result = s.retrieve([], "What is alt text?", index, mock_llm)
        # With no history, should not call the LLM for rewriting
        mock_llm.invoke.assert_not_called()
        assert result.query == "What is alt text?"


class TestS3RewriteHyDE:
    def test_retrieve_calls_llm_twice(self, mock_llm, mock_index, sample_history):
        index, docs = mock_index
        # First call: rewrite; second call: hypothetical answer
        mock_llm.invoke.side_effect = [
            AIMessage(content="What is alt text in WCAG?"),
            AIMessage(
                content="Alt text is a text alternative for images. WCAG SC 1.1.1 requires it."
            ),
        ]
        s = S3RewriteHyDE(k=2)
        result = s.retrieve(sample_history, "What about images?", index, mock_llm)
        assert mock_llm.invoke.call_count == 2
        # Retrieval query should be the hypothetical answer
        assert "WCAG SC 1.1.1" in result.query or "alt text" in result.query.lower()

    def test_retrieve_no_history(self, mock_llm, mock_index):
        index, docs = mock_index
        mock_llm.invoke.return_value = AIMessage(content="Hypothetical answer about alt text.")
        s = S3RewriteHyDE(k=2)
        s.retrieve([], "What is alt text?", index, mock_llm)
        # No rewrite (no history), one HyDE call
        assert mock_llm.invoke.call_count == 1


class TestS4RewriteMultiQuery:
    def test_retrieve_generates_paraphrases_and_fuses(self, mock_llm, mock_index, sample_history):
        index, docs = mock_index
        mock_llm.invoke.side_effect = [
            AIMessage(content="What is WCAG alt text requirement?"),  # rewrite
            AIMessage(
                content="Alt text requirements WCAG\nImage description WCAG\nNon-text content WCAG"
            ),  # paraphrases
        ]
        s = S4RewriteMultiQuery(k=2, n_paraphrases=3)
        s.retrieve(sample_history, "What about images?", index, mock_llm)
        assert mock_llm.invoke.call_count == 2
        # Should have called similarity_search multiple times (1 rewrite + 3 paraphrases)
        assert index.similarity_search.call_count == 4

    def test_reciprocal_rank_fusion(self):
        from langchain_core.documents import Document

        from carag.strategies.s4_multi_query import reciprocal_rank_fusion

        d1 = Document(page_content="A", metadata={"chunk_id": "c1"})
        d2 = Document(page_content="B", metadata={"chunk_id": "c2"})
        d3 = Document(page_content="C", metadata={"chunk_id": "c3"})
        # d1 appears in both lists, d2 and d3 only in one
        lists = [[d1, d2], [d1, d3]]
        fused = reciprocal_rank_fusion(lists)
        # d1 should be first (appears in both lists)
        assert fused[0].metadata["chunk_id"] == "c1"


class TestS5SummaryMemory:
    def test_build_generation_context_with_long_history(self, mock_llm, mock_index):
        index, docs = mock_index
        mock_llm.invoke.return_value = AIMessage(
            content="Summary of earlier discussion about WCAG."
        )
        s = S5SummaryMemory(k=2, summary_max_tokens=100, recent_turns_kept=2)
        long_history = [
            ("human", "What is WCAG?"),
            ("assistant", "WCAG is a standard."),
            ("human", "What level is AA?"),
            ("assistant", "AA is the middle level."),
            ("human", "What about images?"),
            ("assistant", "Images need alt text."),
        ]
        ctx = s.build_generation_context(long_history, "What about mobile?", docs, mock_llm)
        assert "Summary" in ctx or "summary" in ctx.lower() or "Recent" in ctx

    def test_build_generation_context_short_history(self, mock_llm, mock_index):
        index, docs = mock_index
        s = S5SummaryMemory(k=2, summary_max_tokens=100, recent_turns_kept=2)
        short_history = [("human", "What is WCAG?"), ("assistant", "It is a standard.")]
        s.build_generation_context(short_history, "Tell more", docs, mock_llm)
        # Short history: should not call LLM for summarization
        mock_llm.invoke.assert_not_called()


class TestStrategyRegistry:
    def test_get_strategy_all_ids(self):
        for sid in ["S0", "S1", "S2", "S3", "S4", "S5"]:
            s = get_strategy(sid, k=3)
            assert s.strategy_id == sid

    def test_get_strategy_invalid(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("S99")
