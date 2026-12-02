"""Foundry LLM + embedding clients with SQLite disk cache."""

from __future__ import annotations

from pathlib import Path

from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from carag.config import get_settings


def _init_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(cache_dir / "llm_cache.db")
    set_llm_cache(SQLiteCache(database_path=db_path))


def get_chat_llm(temperature: float = 0.0) -> AzureChatOpenAI:
    s = get_settings()
    _init_cache(s.llm_cache_dir)
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_chat_deployment,
        temperature=temperature,
        model_kwargs={"seed": get_settings().random_seed},
    )


def get_embeddings() -> AzureOpenAIEmbeddings:
    s = get_settings()
    return AzureOpenAIEmbeddings(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_embed_deployment,
    )
