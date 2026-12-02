"""Central config: reads .env + YAML configs, exposes a single Settings object."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Azure / Foundry
    azure_openai_endpoint: str = Field(default="")
    azure_openai_api_key: str = Field(default="")
    azure_openai_api_version: str = Field(default="2024-12-01-preview")
    azure_chat_deployment: str = Field(default="gpt-4o-mini")
    azure_embed_deployment: str = Field(default="text-embedding-3-small")

    # Databricks / MLflow
    databricks_host: str = Field(default="")
    databricks_token: str = Field(default="")
    mlflow_tracking_uri: str = Field(default="databricks")
    mlflow_experiment_name: str = Field(default="/Users/user/carag-eval")

    # Paths
    data_dir: Path = Field(default=REPO_ROOT / "data")
    delta_export_dir: Path = Field(default=REPO_ROOT / "data" / "delta_export")
    faiss_index_dir: Path = Field(default=REPO_ROOT / "data" / "faiss_index")
    llm_cache_dir: Path = Field(default=REPO_ROOT / ".llm_cache")

    # Reproducibility
    random_seed: int = Field(default=42)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_yaml_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def get_eval_config() -> dict:
    return load_yaml_config(REPO_ROOT / "configs" / "eval.yaml")["eval"]


@lru_cache(maxsize=1)
def get_strategies_config() -> dict:
    return load_yaml_config(REPO_ROOT / "configs" / "strategies.yaml")["strategies"]
