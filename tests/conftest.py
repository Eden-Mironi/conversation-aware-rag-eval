"""Shared test fixtures — all LLM calls are mocked, so tests are free and fast."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


@pytest.fixture
def mock_llm():
    """A mock LLM that returns a fixed answer."""
    llm = MagicMock()
    llm.invoke = MagicMock(
        return_value=AIMessage(content="Mock answer about accessibility standards.")
    )
    return llm


@pytest.fixture
def mock_index():
    """A mock FAISS index that returns two fixed documents."""
    docs = [
        Document(
            page_content="WCAG 2.1 Success Criterion 1.1.1 requires text alternatives.",
            metadata={
                "chunk_id": "chunk_001",
                "url": "https://www.w3.org/TR/WCAG22/",
                "section_title": "1.1.1 Non-text Content",
            },
        ),
        Document(
            page_content="Alternative text for images should be concise and descriptive.",
            metadata={
                "chunk_id": "chunk_002",
                "url": "https://www.w3.org/TR/WCAG22/",
                "section_title": "Understanding 1.1.1",
            },
        ),
    ]
    index = MagicMock()
    index.similarity_search = MagicMock(return_value=docs)
    return index, docs


@pytest.fixture
def sample_history():
    return [
        ("human", "What is WCAG 2.1?"),
        ("assistant", "WCAG 2.1 is the Web Content Accessibility Guidelines version 2.1."),
    ]
