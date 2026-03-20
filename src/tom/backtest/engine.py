"""TOM strategy backtest engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tom.calendar.tom_window import make_tom_flag
from tom.evaluation.metrics import (
    annualized_return,
    calmar_ratio,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    ttest_mean,
)


def tom_backtest(
    prices: pd.DataFrame,
    before: int = 1,
    after: int = 3,
    cost_rt_bps: float = 1.0,
) -> dict:
    """Run TOM long / non-TOM cash backtest.

    Parameters
    ----------
    prices : DataFrame with 'Close' column.
    before, after : TOM window parameters.
    cost_rt_bps : round-trip cost in bps per entry+exit.

    Returns
    -------
    dict with keys: pnl_tom, pnl_bh, flag, stats
    """
    close = prices["Close"]
    ret = np.log(close / close.shift(1)).dropna()

    flag = make_tom_flag(ret.index, before=before, after=after)

    # TOM strategy: hold during TOM, cash otherwise
    pnl_gross = ret.where(flag, 0.0)

    # Cost: incurred on each transition (enter/exit TOM window)
    transitions = flag.astype(int).diff().abs().fillna(0)
    # Each transition is a one-way trade; a round-trip = entry + exit
    # We charge half the RT cost on each transition
    cost_per_transition = cost_rt_bps / 2.0 / 10_000
    cost_series = transitions * cost_per_transition
    pnl_net = pnl_gross - cost_series

    # Buy-and-hold
    pnl_bh = ret.copy()

    # Non-TOM (the inverse strategy)
    pnl_nontom = ret.where(~flag, 0.0)

    # Stats
    t_tom, p_tom = ttest_mean(pnl_net[flag])
    n_entries = (transitions > 0).sum() // 2  # approximate round-trips

    stats = {
        "before": before,
        "after": after,
        "cost_rt_bps": cost_rt_bps,
        "n_days": len(ret),
        "n_tom_days": int(flag.sum()),
        "n_nontom_days": int((~flag).sum()),
        "tom_frac": flag.mean(),
        "n_roundtrips": int(n_entries),
        "ann_cost_%": float(cost_series.sum() / (len(ret) / 252) * 100),
        # TOM strategy (net)
        "tom_ann_ret": annualized_return(pnl_net),
        "tom_sharpe": sharpe_ratio(pnl_net),
        "tom_max_dd": max_drawdown(pnl_net),
        "tom_calmar": calmar_ratio(pnl_net),
        "tom_hit_%": hit_rate(pnl_net[flag]) * 100,
        "tom_t_stat": t_tom,
        "tom_p_value": p_tom,
        # Buy-and-hold
        "bh_ann_ret": annualized_return(pnl_bh),
        "bh_sharpe": sharpe_ratio(pnl_bh),
        "bh_max_dd": max_drawdown(pnl_bh),
        "bh_calmar": calmar_ratio(pnl_bh),
        "bh_hit_%": hit_rate(pnl_bh) * 100,
        # Non-TOM
        "nontom_ann_ret": annualized_return(pnl_nontom),
        "nontom_sharpe": sharpe_ratio(pnl_nontom),
    }

    return {
        "pnl_tom": pnl_net,
        "pnl_bh": pnl_bh,
        "pnl_nontom": pnl_nontom,
        "pnl_tom_gross": pnl_gross,
        "flag": flag,
        "stats": stats,
    }
