"""Unit tests for the RAG pipeline (mocked)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from carag.pipeline import run_turn, run_conversation, format_docs
from carag.strategies import S0LastQuestion


def test_run_turn_basic(mock_llm, mock_index):
    index, docs = mock_index
    mock_llm.invoke.return_value = AIMessage(content="Alt text is required by WCAG 1.1.1.")
    strategy = S0LastQuestion(k=2)
    result = run_turn([], "What is alt text?", strategy, index, mock_llm)
    assert result.answer == "Alt text is required by WCAG 1.1.1."
    assert result.question == "What is alt text?"
    assert len(result.retrieval.docs) == 2


def test_run_turn_with_history(mock_llm, mock_index, sample_history):
    index, docs = mock_index
    mock_llm.invoke.return_value = AIMessage(content="Images need alt text.")
    strategy = S0LastQuestion(k=2)
    result = run_turn(sample_history, "What about images?", strategy, index, mock_llm)
    assert "Images" in result.answer or "alt" in result.answer.lower()


def test_run_conversation_builds_history(mock_llm, mock_index):
    index, docs = mock_index
    answers = [
        AIMessage(content="WCAG ensures web accessibility."),
        AIMessage(content="AA is the most commonly required level."),
    ]
    mock_llm.invoke.side_effect = answers
    strategy = S0LastQuestion(k=2)
    questions = ["What is WCAG?", "What level is recommended?"]
    results = run_conversation(questions, strategy, index, mock_llm)
    assert len(results) == 2
    assert results[0].answer == "WCAG ensures web accessibility."
    assert results[1].answer == "AA is the most commonly required level."


def test_format_docs_includes_title_and_url(mock_index):
    _, docs = mock_index
    formatted = format_docs(docs)
    assert "1.1.1 Non-text Content" in formatted
    assert "www.w3.org" in formatted
    assert "WCAG 2.1" in formatted
