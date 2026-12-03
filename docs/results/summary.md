# Evaluation Results Summary

**Winner: S2**

Mean difference vs. S0 baseline (95% CI, Holm-corrected p-value)

| Strategy | Metric | Δ Mean | 95% CI | p (Holm) | Significant |
|----------|--------|--------|--------|----------|-------------|
| S1 | faithfulness | +0.040 | [-0.005, +0.089] | 0.209 |  |
| S2 | faithfulness | +0.048 | [+0.006, +0.093] | 0.209 |  |
| S3 | faithfulness | +0.029 | [-0.024, +0.085] | 0.310 |  |
| S4 | faithfulness | +0.042 | [-0.002, +0.088] | 0.209 |  |
| S5 | faithfulness | +0.044 | [-0.004, +0.095] | 0.209 |  |
| S1 | context_precision | +0.202 | [+0.140, +0.265] | 0.000 | ✓ |
| S2 | context_precision | +0.198 | [+0.133, +0.265] | 0.000 | ✓ |
| S3 | context_precision | +0.203 | [+0.133, +0.273] | 0.000 | ✓ |
| S4 | context_precision | +0.191 | [+0.123, +0.261] | 0.000 | ✓ |
| S5 | context_precision | +0.198 | [+0.133, +0.265] | 0.000 | ✓ |
| S1 | context_recall | +0.125 | [+0.033, +0.217] | 0.111 |  |
| S2 | context_recall | +0.117 | [+0.042, +0.192] | 0.066 |  |
| S3 | context_recall | +0.088 | [+0.000, +0.175] | 0.209 |  |
| S4 | context_recall | +0.117 | [+0.033, +0.200] | 0.111 |  |
| S5 | context_recall | +0.117 | [+0.042, +0.192] | 0.066 |  |
| S1 | retrieval_hit_rate | +0.283 | [+0.175, +0.392] | 0.000 | ✓ |
| S2 | retrieval_hit_rate | +0.308 | [+0.200, +0.417] | 0.000 | ✓ |
| S3 | retrieval_hit_rate | +0.225 | [+0.108, +0.342] | 0.009 | ✓ |
| S4 | retrieval_hit_rate | +0.317 | [+0.200, +0.425] | 0.000 | ✓ |
| S5 | retrieval_hit_rate | +0.308 | [+0.200, +0.417] | 0.000 | ✓ |

## Decision

**S2** is the winning strategy. It significantly outperforms the S0 baseline on context_precision, retrieval_hit_rate (e.g., context_precision: Δ=+0.198, 95% CI [+0.133, +0.265], p=0.000 after Holm correction). S5 uses S2 as its retrieval strategy.
