"""Tests for tom.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tom.evaluation.metrics import (
    annualized_return,
    calmar_ratio,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    ttest_mean,
)


def _pnl(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestSharpeRatio:
    def test_positive(self):
        # Non-constant positive series
        np.random.seed(0)
        pnl = pd.Series(np.random.normal(0.001, 0.01, 252))
        assert sharpe_ratio(pnl) > 0

    def test_zero_std(self):
        assert np.isnan(sharpe_ratio(_pnl([0.0, 0.0, 0.0])))

    def test_negative(self):
        pnl = _pnl([-0.01] * 100)
        assert sharpe_ratio(pnl) < 0


class TestMaxDrawdown:
    def test_no_drawdown(self):
        pnl = _pnl([0.01, 0.01, 0.01])
        assert max_drawdown(pnl) == 0.0

    def test_known_drawdown(self):
        pnl = _pnl([0.10, -0.20, 0.05])
        # cum = [0.10, -0.10, -0.05]
        # peak = [0.10, 0.10, 0.10]
        # dd = [0.0, -0.20, -0.15]
        assert max_drawdown(pnl) == pytest.approx(-0.20)


class TestHitRate:
    def test_all_positive(self):
        assert hit_rate(_pnl([0.01, 0.02, 0.03])) == 1.0

    def test_mixed(self):
        assert hit_rate(_pnl([0.01, -0.01, 0.01, -0.01])) == pytest.approx(0.5)


class TestTtestMean:
    def test_significant(self):
        np.random.seed(42)
        pnl = pd.Series(np.random.normal(0.01, 0.02, 1000))
        t, p = ttest_mean(pnl)
        assert t > 2
        assert p < 0.05

    def test_zero_mean(self):
        np.random.seed(42)
        pnl = pd.Series(np.random.normal(0, 0.02, 1000))
        t, p = ttest_mean(pnl)
        assert p > 0.01  # likely not significant
