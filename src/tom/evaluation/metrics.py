"""Evaluation metrics for TOM strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def sharpe_ratio(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised Sharpe (zero risk-free rate)."""
    if pnl.std() == 0:
        return np.nan
    return float(pnl.mean() / pnl.std() * np.sqrt(periods_per_year))


def annualized_return(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Simple annualised return = sum / years."""
    years = len(pnl) / periods_per_year
    if years == 0:
        return np.nan
    return float(pnl.sum() / years)


def max_drawdown(pnl: pd.Series) -> float:
    """Maximum drawdown as negative fraction of peak cumulative P&L."""
    cum = pnl.cumsum()
    dd = cum - cum.cummax()
    return float(dd.min())


def hit_rate(pnl: pd.Series) -> float:
    """Fraction of days with positive P&L."""
    return float((pnl > 0).mean())


def calmar_ratio(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised return / |max drawdown|."""
    mdd = abs(max_drawdown(pnl))
    if mdd == 0:
        return np.nan
    return annualized_return(pnl, periods_per_year) / mdd


def ttest_mean(series: pd.Series) -> tuple[float, float]:
    """One-sample t-test: is the mean significantly different from zero?"""
    clean = series.dropna()
    if len(clean) < 3:
        return np.nan, np.nan
    t, p = stats.ttest_1samp(clean, 0)
    return float(t), float(p)
