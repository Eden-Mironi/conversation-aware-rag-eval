"""RAG strategies S0–S5."""

from carag.strategies.base import BaseStrategy
from carag.strategies.s0_last_question import S0LastQuestion
from carag.strategies.s1_concatenation import S1Concatenation
from carag.strategies.s2_rewrite import S2StandaloneRewrite
from carag.strategies.s3_hyde import S3RewriteHyDE
from carag.strategies.s4_multi_query import S4RewriteMultiQuery
from carag.strategies.s5_summary_memory import S5SummaryMemory

STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    "S0": S0LastQuestion,
    "S1": S1Concatenation,
    "S2": S2StandaloneRewrite,
    "S3": S3RewriteHyDE,
    "S4": S4RewriteMultiQuery,
    "S5": S5SummaryMemory,
}


def get_strategy(strategy_id: str, **kwargs) -> BaseStrategy:
    cls = STRATEGY_REGISTRY.get(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy '{strategy_id}'. Valid: {list(STRATEGY_REGISTRY)}")
    return cls(**kwargs)


__all__ = [
    "BaseStrategy",
    "S0LastQuestion",
    "S1Concatenation",
    "S2StandaloneRewrite",
    "S3RewriteHyDE",
    "S4RewriteMultiQuery",
    "S5SummaryMemory",
    "STRATEGY_REGISTRY",
    "get_strategy",
]
