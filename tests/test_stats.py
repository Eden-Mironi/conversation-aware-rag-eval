"""Unit tests for the statistics module."""

from __future__ import annotations

import numpy as np
import pytest

from carag.stats import (
    holm_correction,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)


def test_bootstrap_ci_zero_diff():
    rng = np.random.default_rng(42)
    a = rng.normal(0.5, 0.1, 50)
    obs, lo, hi = paired_bootstrap_ci(a, a, n_bootstrap=1000)
    assert abs(obs) < 1e-10
    # CI should include zero (lo <= 0 <= hi)
    assert lo <= 0 <= hi


def test_bootstrap_ci_positive_diff():
    rng = np.random.default_rng(42)
    a = rng.normal(0.5, 0.05, 50)
    b = a + 0.2  # clear positive shift
    obs, lo, hi = paired_bootstrap_ci(a, b, n_bootstrap=1000)
    assert abs(obs - 0.2) < 0.01
    assert lo > 0  # CI should be entirely positive
    assert hi > 0


def test_permutation_pvalue_null():
    rng = np.random.default_rng(99)
    a = rng.normal(0.5, 0.1, 50)
    p = paired_permutation_pvalue(a, a, n_permutations=1000)
    assert p >= 0.05  # under null, p should be large


def test_permutation_pvalue_alternative():
    rng = np.random.default_rng(99)
    a = rng.normal(0.5, 0.05, 100)
    b = a + 0.3
    p = paired_permutation_pvalue(a, b, n_permutations=1000)
    assert p < 0.05  # large consistent shift should be significant


def test_holm_correction_monotone():
    p_values = [0.01, 0.04, 0.03, 0.001]
    adjusted = holm_correction(p_values)
    assert len(adjusted) == len(p_values)
    # All adjusted p-values should be >= original
    for p, adj in zip(p_values, adjusted):
        assert adj >= p - 1e-10
    # All should be <= 1.0
    assert all(adj <= 1.0 for adj in adjusted)


def test_holm_correction_single():
    adjusted = holm_correction([0.03])
    assert len(adjusted) == 1
    assert abs(adjusted[0] - 0.03) < 1e-10
