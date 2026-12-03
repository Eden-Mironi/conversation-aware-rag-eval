"""Foundry LLM + embedding clients with SQLite disk cache.

The new Azure AI Foundry endpoint (services.ai.azure.com/openai/v1) uses the
standard OpenAI-compatible API, so we use ChatOpenAI/OpenAIEmbeddings with a
custom base_url instead of the Azure-specific classes.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from carag.config import get_settings


def _init_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(cache_dir / "llm_cache.db")
    set_llm_cache(SQLiteCache(database_path=db_path))


def get_chat_llm(temperature: float = 0.0) -> ChatOpenAI:
    s = get_settings()
    _init_cache(s.llm_cache_dir)
    return ChatOpenAI(
        base_url=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        model=s.azure_chat_deployment,
        temperature=temperature,
        model_kwargs={"seed": s.random_seed},
    )


def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    return OpenAIEmbeddings(
        base_url=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        model=s.azure_embed_deployment,
    )
