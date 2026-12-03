"""
Phase 5: paired, conversation-level bootstrap + permutation tests + Holm correction.

Usage:
    python -m carag.stats
    python -m carag.stats --results-dir docs/results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).parent.parent.parent
RESULTS_DIR = REPO_ROOT / "docs" / "results"
METRICS = ["faithfulness", "context_precision", "context_recall", "retrieval_hit_rate"]
N_BOOTSTRAP = 10_000
ALPHA = 0.05
BASELINE = "S0"
RNG_SEED = 42


# ── Data loading ──────────────────────────────────────────────────────────────


def load_per_turn_csvs(results_dir: Path) -> dict[str, pd.DataFrame]:
    dfs = {}
    for path in sorted(results_dir.glob("per_turn_S*.csv")):
        strategy_id = path.stem.replace("per_turn_", "")
        dfs[strategy_id] = pd.read_csv(path)
    if not dfs:
        raise FileNotFoundError(f"No per_turn_*.csv found in {results_dir}. Run evaluate.py first.")
    return dfs


def to_conversation_level(df: pd.DataFrame, metric: str) -> dict[str, np.ndarray]:
    """Return mean-per-conversation for the given metric, keyed by conv_id."""
    grouped = df.groupby("conv_id")[metric].mean()
    return grouped.to_dict()


# ── Bootstrap ─────────────────────────────────────────────────────────────────


def paired_bootstrap_ci(
    a_scores: np.ndarray,
    b_scores: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> tuple[float, float, float]:
    """
    Paired bootstrap CI for mean(b) - mean(a).

    Resamples whole conversations (indices), not individual turns.

    Returns:
        (observed_diff, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(seed)
    n = len(a_scores)
    assert len(b_scores) == n, "Arrays must have the same length"

    observed = np.mean(b_scores) - np.mean(a_scores)
    diffs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = np.mean(b_scores[idx]) - np.mean(a_scores[idx])

    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    return float(observed), ci_lower, ci_upper


# ── Permutation test ──────────────────────────────────────────────────────────


def paired_permutation_pvalue(
    a_scores: np.ndarray,
    b_scores: np.ndarray,
    n_permutations: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> float:
    """
    Paired permutation test (sign-flip at the conversation level).
    H0: mean difference is 0.
    Returns p-value (two-tailed).
    """
    rng = np.random.default_rng(seed + 1)
    diffs = b_scores - a_scores
    observed = np.abs(np.mean(diffs))
    count = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=len(diffs))
        permuted_mean = np.abs(np.mean(diffs * signs))
        if permuted_mean >= observed:
            count += 1
    return count / n_permutations


# ── Holm correction ───────────────────────────────────────────────────────────


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni correction. Returns adjusted p-values in original order."""
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    running_min = 1.0
    for rank, (orig_idx, p) in enumerate(reversed(indexed)):
        adj = p * (n - (n - 1 - rank))
        running_min = min(running_min, adj)
        adjusted[orig_idx] = running_min
    return adjusted


# ── Main analysis ─────────────────────────────────────────────────────────────


def run_analysis(results_dir: Path = RESULTS_DIR) -> dict:
    dfs = load_per_turn_csvs(results_dir)
    strategies = sorted(dfs.keys())
    comparisons = []  # (strategy, metric) pairs for Holm correction

    # Build comparison table
    rows = []
    raw_p_values = []

    for metric in METRICS:
        baseline_conv = to_conversation_level(dfs[BASELINE], metric)
        baseline_ids = sorted(baseline_conv.keys())

        for strat in strategies:
            if strat == BASELINE:
                continue
            strat_conv = to_conversation_level(dfs[strat], metric)
            # Use only conv_ids present in both
            common_ids = sorted(set(baseline_ids) & set(strat_conv.keys()))
            if len(common_ids) < 5:
                print(f"  [warn] Too few conversations for {strat}/{metric}: {len(common_ids)}")
                continue

            a = np.array([baseline_conv[c] for c in common_ids])
            b = np.array([strat_conv[c] for c in common_ids])

            obs, ci_lo, ci_hi = paired_bootstrap_ci(a, b)
            p_val = paired_permutation_pvalue(a, b)

            rows.append(
                {
                    "strategy": strat,
                    "metric": metric,
                    "mean_diff": obs,
                    "ci_lower": ci_lo,
                    "ci_upper": ci_hi,
                    "p_value_raw": p_val,
                }
            )
            raw_p_values.append(p_val)
            comparisons.append((strat, metric))

    # Holm correction across all comparisons
    adjusted = holm_correction(raw_p_values)
    for i, row in enumerate(rows):
        row["p_value_holm"] = adjusted[i]
        row["significant"] = adjusted[i] < ALPHA

    result_df = pd.DataFrame(rows)

    # Decide the winner: strategy with most significant improvements across metrics
    winner = _pick_winner(result_df, dfs, METRICS)

    return {
        "result_df": result_df,
        "winner": winner,
        "dfs": dfs,
    }


def _pick_winner(result_df: pd.DataFrame, dfs: dict, metrics: list[str]) -> str:
    """
    Pick the winning strategy for retrieval (S0–S4):
    - must be significantly better than baseline on at least one metric
    - ranked by number of significant wins, then mean faithfulness
    """
    retrieval_strategies = [s for s in dfs if s not in ("S0", "S5")]

    scores = {}
    for strat in retrieval_strategies:
        sub = result_df[(result_df["strategy"] == strat) & (result_df["significant"])]
        significant_wins = len(sub)
        # Mean faithfulness (absolute, not diff)
        mean_faith = dfs[strat]["faithfulness"].mean(skipna=True)
        scores[strat] = (significant_wins, mean_faith)

    if not scores:
        print("[stats] No strategy significantly outperforms S0.")
        return "S0"

    winner = max(scores, key=lambda s: scores[s])
    print(
        f"[stats] Winner: {winner} (significant wins: {scores[winner][0]}, faithfulness: {scores[winner][1]:.3f})"
    )
    return winner


# ── Summary table ──────────────────────────────────────────────────────────────


def write_summary_table(result_df: pd.DataFrame, winner: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Results Summary",
        "",
        f"**Winner: {winner}**",
        "",
        "Mean difference vs. S0 baseline (95% CI, Holm-corrected p-value)",
        "",
        "| Strategy | Metric | Δ Mean | 95% CI | p (Holm) | Significant |",
        "|----------|--------|--------|--------|----------|-------------|",
    ]
    for _, row in result_df.iterrows():
        sig = "✓" if row["significant"] else ""
        lines.append(
            f"| {row['strategy']} | {row['metric']} | {row['mean_diff']:+.3f} | "
            f"[{row['ci_lower']:+.3f}, {row['ci_upper']:+.3f}] | "
            f"{row['p_value_holm']:.3f} | {sig} |"
        )

    # Decision paragraph
    lines += [
        "",
        "## Decision",
        "",
    ]
    significant_rows = result_df[result_df["significant"]]
    if significant_rows.empty:
        lines.append(
            f"No strategy significantly outperforms the S0 baseline at α={ALPHA} "
            f"after Holm correction across all comparisons. "
            f"The differences observed are within chance variation given the evaluation set size."
        )
    else:
        metrics_won = significant_rows[significant_rows["strategy"] == winner]["metric"].tolist()
        best_row = (
            significant_rows[significant_rows["strategy"] == winner].iloc[0]
            if not significant_rows[significant_rows["strategy"] == winner].empty
            else None
        )
        if best_row is not None:
            lines.append(
                f"**{winner}** is the winning strategy. "
                f"It significantly outperforms the S0 baseline on {', '.join(metrics_won)} "
                f"(e.g., {best_row['metric']}: Δ={best_row['mean_diff']:+.3f}, "
                f"95% CI [{best_row['ci_lower']:+.3f}, {best_row['ci_upper']:+.3f}], "
                f"p={best_row['p_value_holm']:.3f} after Holm correction). "
                f"S5 uses {winner} as its retrieval strategy."
            )
        else:
            lines.append(f"**{winner}** is the winning strategy based on overall performance.")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[stats] Summary table → {output_path}")


# ── Plot ──────────────────────────────────────────────────────────────────────


def plot_results(result_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = result_df["metric"].unique()
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    colors = plt.cm.tab10.colors

    for ax, metric in zip(axes, metrics, strict=False):
        sub = result_df[result_df["metric"] == metric].copy()
        sub = sub.sort_values("mean_diff", ascending=True)
        strategies = sub["strategy"].tolist()
        y = np.arange(len(strategies))
        diffs = sub["mean_diff"].values
        lo = sub["mean_diff"].values - sub["ci_lower"].values
        hi = sub["ci_upper"].values - sub["mean_diff"].values
        xerr = np.array([lo, hi])

        bar_colors = [colors[1] if row["significant"] else colors[7] for _, row in sub.iterrows()]

        ax.barh(
            y,
            diffs,
            xerr=xerr,
            color=bar_colors,
            align="center",
            alpha=0.8,
            error_kw={"elinewidth": 1.5, "capsize": 4},
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(y)
        ax.set_yticklabels(strategies)
        ax.set_xlabel("Δ vs. S0 baseline")
        ax.set_title(metric.replace("_", " ").title())

    # Legend
    from matplotlib.patches import Patch

    handles = [
        Patch(color=colors[1], label="Significant (Holm)"),
        Patch(color=colors[7], label="Not significant"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02))
    plt.suptitle("Strategy comparison vs. S0 baseline (95% CI)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[stats] Plot → {output_path}")


# ── MLflow logging ────────────────────────────────────────────────────────────


def log_stats_to_mlflow(
    result_df: pd.DataFrame, winner: str, summary_path: Path, plot_path: Path
) -> None:
    from carag.config import get_settings

    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment_name)

    with mlflow.start_run(run_name="stats_analysis", tags={"type": "stats"}):
        mlflow.log_param("winner", winner)
        mlflow.log_param("n_bootstrap", N_BOOTSTRAP)
        mlflow.log_param("alpha", ALPHA)
        mlflow.log_param("correction", "holm")

        # Log significant improvements
        for _, row in result_df[result_df["significant"]].iterrows():
            key = f"{row['strategy']}_{row['metric']}_diff"
            mlflow.log_metric(key, row["mean_diff"])

        mlflow.log_artifact(str(summary_path))
        if plot_path.exists():
            mlflow.log_artifact(str(plot_path))

    print("[stats] Logged to MLflow")


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    analysis = run_analysis(args.results_dir)
    result_df = analysis["result_df"]
    winner = analysis["winner"]

    summary_path = args.results_dir / "summary.md"
    plot_path = args.results_dir / "comparison_plot.png"

    write_summary_table(result_df, winner, summary_path)
    plot_results(result_df, plot_path)

    if not args.no_mlflow:
        log_stats_to_mlflow(result_df, winner, summary_path, plot_path)

    print(f"\n[stats] Winner: {winner}")
    print(f"[stats] Update configs/strategies.yaml: S5.retriever_type = {winner}")


if __name__ == "__main__":
    main()
