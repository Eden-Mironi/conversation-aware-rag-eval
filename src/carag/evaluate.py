"""
Evaluate all strategies over the eval set with RAGAS + retrieval hit rate.
Logs each strategy run to MLflow.

Usage:
    python -m carag.evaluate --mode smoke   # 20 turns, S0+S2
    python -m carag.evaluate --mode full    # all turns, all strategies
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mlflow
import nest_asyncio
import numpy as np
import pandas as pd
from tqdm import tqdm

# Prevent asyncio.run() inside RAGAS from closing the shared event loop
nest_asyncio.apply()

REPO_ROOT = Path(__file__).parent.parent.parent

# Load .env early
try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from carag.config import get_eval_config, get_settings, get_strategies_config
from carag.data import build_faiss_index
from carag.llm import get_chat_llm
from carag.pipeline import run_turn
from carag.strategies import get_strategy

EVAL_DATA_PATH = REPO_ROOT / "eval_data" / "conversations.jsonl"
RESULTS_DIR = REPO_ROOT / "docs" / "results"


# ── Cost estimation ───────────────────────────────────────────────────────────

# gpt-4o-mini pricing (Dec 2025): $0.15 / 1M input tokens, $0.60 / 1M output tokens
# Rough estimate per turn: 1 generation call (~2k tokens in, ~300 tokens out)
#   + ~5 RAGAS judge calls (~1k in, ~100 out each)
INPUT_COST_PER_1M = 0.15
OUTPUT_COST_PER_1M = 0.60
AVG_INPUT_TOKENS_PER_TURN = 2000
AVG_OUTPUT_TOKENS_PER_TURN = 300
RAGAS_CALLS_PER_TURN = 5
RAGAS_INPUT_TOKENS = 1000
RAGAS_OUTPUT_TOKENS = 100


def estimate_cost(n_turns: int, n_strategies: int) -> float:
    gen_in = n_turns * n_strategies * AVG_INPUT_TOKENS_PER_TURN
    gen_out = n_turns * n_strategies * AVG_OUTPUT_TOKENS_PER_TURN
    judge_in = n_turns * n_strategies * RAGAS_CALLS_PER_TURN * RAGAS_INPUT_TOKENS
    judge_out = n_turns * n_strategies * RAGAS_CALLS_PER_TURN * RAGAS_OUTPUT_TOKENS
    total_in = gen_in + judge_in
    total_out = gen_out + judge_out
    return total_in * INPUT_COST_PER_1M / 1e6 + total_out * OUTPUT_COST_PER_1M / 1e6


def print_cost_estimate(n_turns: int, n_strategies: int, max_cost: float) -> None:
    cost = estimate_cost(n_turns, n_strategies)
    gen_calls = n_turns * n_strategies
    judge_calls = gen_calls * RAGAS_CALLS_PER_TURN
    print("\n" + "=" * 60)
    print("COST ESTIMATE")
    print("=" * 60)
    print(f"  Turns:          {n_turns}")
    print(f"  Strategies:     {n_strategies}")
    print(f"  Generation calls: {gen_calls:,}")
    print(f"  RAGAS judge calls: {judge_calls:,}")
    print(f"  Estimated cost: ${cost:.2f} (limit: ${max_cost:.2f})")
    print("=" * 60 + "\n")
    if cost > max_cost:
        print(f"ERROR: Estimated cost ${cost:.2f} exceeds limit ${max_cost:.2f}. Aborting.")
        print("Pass --force to override, or reduce turns/strategies.")
        sys.exit(1)


# ── Data loading ──────────────────────────────────────────────────────────────


def load_eval_conversations(path: Path = EVAL_DATA_PATH) -> list[dict]:
    convs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                convs.append(json.loads(line))
    return convs


def flatten_turns(conversations: list[dict]) -> list[dict]:
    """Return a list of individual turns, each with conv_id and turn_index."""
    turns = []
    for conv in conversations:
        for i, turn in enumerate(conv.get("turns", [])):
            if turn.get("type") == "follow_up":
                turns.append(
                    {
                        "conv_id": conv["conv_id"],
                        "turn_index": i,
                        "history": turn["history"],
                        "question": turn["question"],
                        "gold_rewrite": turn.get("gold_rewrite", ""),
                        "reference_answer": turn["reference_answer"],
                        "gold_chunk_ids": turn.get("gold_chunk_ids", []),
                    }
                )
    return turns


def eval_set_hash(path: Path = EVAL_DATA_PATH) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# ── Retrieval hit rate ────────────────────────────────────────────────────────


def retrieval_hit_rate(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """Fraction of gold chunks that appear in the retrieved set."""
    if not gold_ids:
        return float("nan")
    hits = sum(1 for g in gold_ids if g in retrieved_ids)
    return hits / len(gold_ids)


# ── RAGAS evaluation ──────────────────────────────────────────────────────────


def run_ragas_on_turn(
    question: str,
    answer: str,
    contexts: list[str],
    reference: str,
    llm,
    embeddings,
) -> dict[str, float]:
    """Run RAGAS faithfulness, context_precision, context_recall on one turn."""
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from ragas import evaluate as ragas_evaluate
            from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import (
                Faithfulness,
                LLMContextPrecisionWithReference,
                LLMContextRecall,
            )

        ragas_llm = LangchainLLMWrapper(llm)
        LangchainEmbeddingsWrapper(embeddings)

        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=reference,
        )
        dataset = EvaluationDataset(samples=[sample])

        metrics = [
            Faithfulness(llm=ragas_llm),
            LLMContextPrecisionWithReference(llm=ragas_llm),
            LLMContextRecall(llm=ragas_llm),
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ragas_evaluate(dataset=dataset, metrics=metrics)

        df = result.to_pandas()

        def _get(cols):
            for c in cols:
                if c in df.columns:
                    return float(df[c].iloc[0])
            return float("nan")

        return {
            "faithfulness": _get(["faithfulness"]),
            "context_precision": _get(
                ["llm_context_precision_with_reference", "context_precision_with_reference"]
            ),
            "context_recall": _get(["context_recall"]),
        }
    except Exception as e:
        print(f"  [warn] RAGAS failed: {e}")
        return {
            "faithfulness": float("nan"),
            "context_precision": float("nan"),
            "context_recall": float("nan"),
        }


# ── Per-strategy evaluation ───────────────────────────────────────────────────


def evaluate_strategy(
    strategy_id: str,
    turns: list[dict],
    index,
    llm,
    embeddings,
) -> pd.DataFrame:
    cfg = get_eval_config()
    strategy = get_strategy(strategy_id, k=cfg["k"])
    rows = []

    for turn in tqdm(turns, desc=f"[{strategy_id}]"):
        history = [(t["role"], t["content"]) for t in turn["history"]]
        result = run_turn(history, turn["question"], strategy, index, llm)
        contexts = [d.page_content for d in result.retrieval.docs]
        retrieved_ids = result.retrieval.chunk_ids

        ragas_scores = run_ragas_on_turn(
            question=turn["question"],
            answer=result.answer,
            contexts=contexts,
            reference=turn["reference_answer"],
            llm=llm,
            embeddings=embeddings,
        )

        hit_rate = retrieval_hit_rate(retrieved_ids, turn["gold_chunk_ids"])

        rows.append(
            {
                "conv_id": turn["conv_id"],
                "turn_index": turn["turn_index"],
                "strategy": strategy_id,
                "question": turn["question"],
                "rewritten_query": result.retrieval.query,
                "answer": result.answer,
                "reference": turn["reference_answer"],
                **ragas_scores,
                "retrieval_hit_rate": hit_rate,
            }
        )

    return pd.DataFrame(rows)


# ── MLflow logging ────────────────────────────────────────────────────────────


def get_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def log_to_mlflow(
    strategy_id: str,
    df: pd.DataFrame,
    delta_version: int,
    ci_mode: bool = False,
) -> None:
    s = get_settings()
    cfg = get_eval_config()

    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment_name)

    run_name = f"{strategy_id}_{'ci' if ci_mode else 'eval'}"
    tags = {"strategy": strategy_id, "ci": str(ci_mode).lower()}

    with mlflow.start_run(run_name=run_name, tags=tags):
        # Params
        mlflow.log_params(
            {
                "strategy": strategy_id,
                "chat_model": cfg["chat_model"],
                "embed_model": cfg["embed_model"],
                "judge_model": cfg["judge_model"],
                "k": cfg["k"],
                "chunk_size": cfg["chunk_size"],
                "delta_version": delta_version,
                "git_sha": get_git_sha(),
                "eval_set_hash": eval_set_hash(),
                "n_turns": len(df),
            }
        )

        # Metrics (mean of numeric columns, skip NaN)
        for col in ["faithfulness", "context_precision", "context_recall", "retrieval_hit_rate"]:
            val = df[col].mean(skipna=True)
            if not np.isnan(val):
                mlflow.log_metric(col, val)

        # Artifacts
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = RESULTS_DIR / f"per_turn_{strategy_id}.csv"
        df.to_csv(csv_path, index=False)
        mlflow.log_artifact(str(csv_path))

        # Config snapshot
        import yaml

        config_snapshot = {
            "eval": cfg,
            "strategy": get_strategies_config().get(strategy_id, {}),
        }
        config_path = RESULTS_DIR / f"config_{strategy_id}.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_snapshot, f)
        mlflow.log_artifact(str(config_path))

    print(f"[mlflow] Logged run for {strategy_id}")


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="smoke: 20 turns, 2 strategies; full: all turns, all strategies",
    )
    parser.add_argument("--force", action="store_true", help="Skip cost confirmation")
    parser.add_argument("--ci", action="store_true", help="Tag MLflow runs as CI")
    parser.add_argument(
        "--faithfulness-threshold",
        type=float,
        default=None,
        help="Fail if mean faithfulness < threshold (used in CI)",
    )
    args = parser.parse_args()

    cfg = get_eval_config()

    # Load eval set
    conversations = load_eval_conversations()
    all_turns = flatten_turns(conversations)

    # Subset for smoke mode
    strategies_cfg = get_strategies_config()
    if args.mode == "smoke":
        strategy_ids = cfg.get("smoke_strategies", ["S0", "S2"])
        all_turns = all_turns[: cfg.get("smoke_n_turns", 20)]
        print(f"[eval] SMOKE mode: {len(all_turns)} turns, strategies {strategy_ids}")
    else:
        strategy_ids = list(strategies_cfg.keys())
        n = cfg.get("full_n_turns") or len(all_turns)
        all_turns = all_turns[:n]
        print(f"[eval] FULL mode: {len(all_turns)} turns, strategies {strategy_ids}")

    # Cost estimate
    print_cost_estimate(len(all_turns), len(strategy_ids), cfg.get("max_cost_usd", 15.0))
    if not args.force and args.mode == "full":
        resp = input("Proceed? [y/N] ")
        if resp.strip().lower() != "y":
            print("Aborted.")
            sys.exit(0)

    # Build index
    index, delta_version = build_faiss_index()

    # LLM clients
    llm = get_chat_llm(temperature=cfg.get("temperature", 0))
    from carag.llm import get_embeddings

    embeddings = get_embeddings()

    # Run each strategy
    all_results: dict[str, pd.DataFrame] = {}
    for sid in strategy_ids:
        print(f"\n[eval] Running strategy {sid}…")
        df = evaluate_strategy(sid, all_turns, index, llm, embeddings)
        all_results[sid] = df
        log_to_mlflow(sid, df, delta_version, ci_mode=args.ci)

    # CI faithfulness gate
    if args.faithfulness_threshold is not None:
        for sid, df in all_results.items():
            mean_f = df["faithfulness"].mean(skipna=True)
            if np.isnan(mean_f) or mean_f < args.faithfulness_threshold:
                print(
                    f"FAIL: {sid} faithfulness {mean_f:.3f} < threshold {args.faithfulness_threshold:.3f}"
                )
                sys.exit(1)
        print(f"[eval] Faithfulness gate passed (threshold={args.faithfulness_threshold})")

    print("\n[eval] Done. Per-turn CSVs saved to docs/results/")


if __name__ == "__main__":
    main()
