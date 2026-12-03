# Evaluation Results Summary

**Winner: S1**

Mean difference vs. S0 baseline (95% CI, Holm-corrected p-value)

| Strategy | Metric | Δ Mean | 95% CI | p (Holm) | Significant |
|----------|--------|--------|--------|----------|-------------|
| S1 | faithfulness | +nan | [+nan, +nan] | 0.000 | ✓ |
| S2 | faithfulness | +nan | [+nan, +nan] | 0.000 | ✓ |
| S3 | faithfulness | +nan | [+nan, +nan] | 0.000 | ✓ |
| S4 | faithfulness | +nan | [+nan, +nan] | 0.000 | ✓ |
| S5 | faithfulness | +nan | [+nan, +nan] | 0.000 | ✓ |
| S1 | context_precision | +nan | [+nan, +nan] | 0.000 | ✓ |
| S2 | context_precision | +nan | [+nan, +nan] | 0.000 | ✓ |
| S3 | context_precision | +nan | [+nan, +nan] | 0.000 | ✓ |
| S4 | context_precision | +nan | [+nan, +nan] | 0.000 | ✓ |
| S5 | context_precision | +nan | [+nan, +nan] | 0.000 | ✓ |
| S1 | context_recall | +0.117 | [+0.017, +0.208] | 0.032 | ✓ |
| S2 | context_recall | +nan | [+nan, +nan] | 0.000 | ✓ |
| S3 | context_recall | +nan | [+nan, +nan] | 0.000 | ✓ |
| S4 | context_recall | +0.125 | [+0.042, +0.208] | 0.017 | ✓ |
| S5 | context_recall | +0.133 | [+0.050, +0.217] | 0.008 | ✓ |
| S1 | retrieval_hit_rate | +0.283 | [+0.175, +0.392] | 0.000 | ✓ |
| S2 | retrieval_hit_rate | +0.308 | [+0.200, +0.417] | 0.000 | ✓ |
| S3 | retrieval_hit_rate | +0.225 | [+0.108, +0.342] | 0.003 | ✓ |
| S4 | retrieval_hit_rate | +0.317 | [+0.200, +0.425] | 0.000 | ✓ |
| S5 | retrieval_hit_rate | +0.308 | [+0.200, +0.417] | 0.000 | ✓ |

## Decision

**S1** is the winning strategy. It significantly outperforms the S0 baseline on faithfulness, context_precision, context_recall, retrieval_hit_rate (e.g., faithfulness: Δ=+nan, 95% CI [+nan, +nan], p=0.000 after Holm correction). S5 uses S1 as its retrieval strategy.
