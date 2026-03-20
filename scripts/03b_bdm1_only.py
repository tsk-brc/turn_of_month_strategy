"""BDM+1 single-day strategy — is the first business day of the month enough?

Phase 1 showed BDM+1 carries ann +76.3% mean return with 66.5% hit rate.
This script tests whether a 1-day-per-month strategy based solely on
BDM+1 beats Wide TOM and buy-and-hold.

Usage
-----
    python scripts/03b_bdm1_only.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd

from tom.backtest.engine import tom_backtest
from tom.calendar.tom_window import bdm_position, make_tom_flag
from tom.data.fetcher import fetch
from tom.evaluation.metrics import (
    annualized_return,
    calmar_ratio,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    ttest_mean,
)


def sep(t: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA")
spy = fetch("SPY")
close = spy["Close"]
ret = np.log(close / close.shift(1)).dropna()
print(f"  SPY: {ret.index[0]:%Y-%m-%d} → {ret.index[-1]:%Y-%m-%d}  n={len(ret)}")

bdm_pos = bdm_position(ret.index)

# ─────────────────────────────────────────────────────────────────────────────
# 1. BDM+1 conditional return analysis
# ─────────────────────────────────────────────────────────────────────────────
sep("1. BDM+1 CONDITIONAL RETURN ANALYSIS")

bdm1_mask = (bdm_pos == 1)
bdm1_ret  = ret[bdm1_mask]
other_ret = ret[~bdm1_mask]

t_bdm1, p_bdm1 = ttest_mean(bdm1_ret)

print(f"""
  BDM+1 days:   n = {len(bdm1_ret)}  ({len(bdm1_ret)/len(ret)*100:.1f}% of trading days)
  All other:     n = {len(other_ret)}

  BDM+1 mean (ann): {bdm1_ret.mean()*252:+.4f}
  Other mean (ann): {other_ret.mean()*252:+.4f}
  Full  mean (ann): {ret.mean()*252:+.4f}

  BDM+1 daily std:  {bdm1_ret.std():.6f}
  Other daily std:  {other_ret.std():.6f}

  BDM+1 hit rate:   {(bdm1_ret>0).mean():.1%}
  Other hit rate:   {(other_ret>0).mean():.1%}

  t-test (BDM+1 mean ≠ 0): t={t_bdm1:+.2f}  p={p_bdm1:.4f}
""")

# Individual BDM position comparison
print("  [BDM position comparison: annualised mean]\n")
print(f"  {'BDM':>5}  {'ann_mean':>9}  {'n':>5}  {'hit%':>5}  {'t':>6}  {'p':>7}")
print(f"  {'─'*5}  {'─'*9}  {'─'*5}  {'─'*5}  {'─'*6}  {'─'*7}")
for pos in [-2, -1, 0, 1, 2, 3, 4, 5]:
    mask = bdm_pos == pos
    r = ret[mask]
    if len(r) < 10:
        continue
    mu = r.mean() * 252
    h  = (r > 0).mean() * 100
    t, p = ttest_mean(r)
    marker = " <<<" if pos == 1 else ""
    print(f"  {pos:>+5d}  {mu:>+9.4f}  {len(r):>5d}  {h:>5.1f}  {t:>+6.2f}  {p:>7.4f}{marker}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. BDM+1 strategy P&L
# ─────────────────────────────────────────────────────────────────────────────
sep("2. STRATEGY CONSTRUCTION")

# Cost: one round-trip per month
# SPY: 1 bps RT (ES mini: 0.5 bps)
COST_BPS = 1.0

# BDM+1 strategy: hold on BDM+1 only, cash on all other days
cost_per_entry = COST_BPS / 10_000  # applied once per BDM+1 day

pnl_bdm1_gross = ret.where(bdm1_mask, 0.0)
cost_series    = bdm1_mask.astype(float) * cost_per_entry
pnl_bdm1_net   = pnl_bdm1_gross - cost_series

# Wide TOM for comparison (before=2, after=3)
r_wide = tom_backtest(spy, before=2, after=3, cost_rt_bps=COST_BPS)
pnl_wide = r_wide["pnl_tom"]

# Buy-and-hold
pnl_bh = ret.copy()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Full-period comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("3. FULL-PERIOD COMPARISON (SPY, 1bps RT)")

def row(label: str, pnl: pd.Series, hold_mask: pd.Series = None) -> dict:
    t, p = ttest_mean(pnl[hold_mask] if hold_mask is not None else pnl)
    return {
        "label":      label,
        "ann_ret":    annualized_return(pnl),
        "sharpe":     sharpe_ratio(pnl),
        "max_dd":     max_drawdown(pnl),
        "calmar":     calmar_ratio(pnl),
        "hit_%":      hit_rate(pnl[hold_mask] if hold_mask is not None else pnl) * 100,
        "in_mkt_%":   hold_mask.mean() * 100 if hold_mask is not None else 100.0,
        "t_stat":     t,
        "p_value":    p,
    }

rows = [
    row("BDM+1 only (1 day/mo)", pnl_bdm1_net, bdm1_mask),
    row("Wide TOM (5 days/mo)",  pnl_wide,     r_wide["flag"]),
    row("Buy & Hold",            pnl_bh),
]

df = pd.DataFrame(rows)

print(f"""
  ┌───────────────────────┬────────────┬────────────┬────────────┐
  │ Metric                │ BDM+1 only │ Wide TOM   │ Buy & Hold │
  ├───────────────────────┼────────────┼────────────┼────────────┤
  │ Ann return            │ {df.iloc[0]['ann_ret']:>+9.2%}  │ {df.iloc[1]['ann_ret']:>+9.2%}  │ {df.iloc[2]['ann_ret']:>+9.2%}  │
  │ Sharpe                │ {df.iloc[0]['sharpe']:>+9.3f}  │ {df.iloc[1]['sharpe']:>+9.3f}  │ {df.iloc[2]['sharpe']:>+9.3f}  │
  │ Max DD                │ {df.iloc[0]['max_dd']:>+9.3f}  │ {df.iloc[1]['max_dd']:>+9.3f}  │ {df.iloc[2]['max_dd']:>+9.3f}  │
  │ Calmar                │ {df.iloc[0]['calmar']:>+9.3f}  │ {df.iloc[1]['calmar']:>+9.3f}  │ {df.iloc[2]['calmar']:>+9.3f}  │
  │ Hit rate (hold days)  │ {df.iloc[0]['hit_%']:>8.1f}%  │ {df.iloc[1]['hit_%']:>8.1f}%  │ {df.iloc[2]['hit_%']:>8.1f}%  │
  │ Days in market        │ {df.iloc[0]['in_mkt_%']:>8.1f}%  │ {df.iloc[1]['in_mkt_%']:>8.1f}%  │    100.0%  │
  │ t-stat                │ {df.iloc[0]['t_stat']:>+9.2f}  │ {df.iloc[1]['t_stat']:>+9.2f}  │            │
  │ p-value               │ {df.iloc[0]['p_value']:>9.4f}  │ {df.iloc[1]['p_value']:>9.4f}  │            │
  └───────────────────────┴────────────┴────────────┴────────────┘
""")

# Sharpe per unit of time in market (capital efficiency)
for i, r in df.iterrows():
    if r["in_mkt_%"] < 100:
        sh_per_pct = r["sharpe"] / (r["in_mkt_%"] / 100)
        print(f"  {r['label']:25}  Sharpe / exposure = {sh_per_pct:+.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Year-by-year
# ─────────────────────────────────────────────────────────────────────────────
sep("4. YEAR-BY-YEAR (SPY)")

bdm1_yby = pnl_bdm1_net.resample("Y").sum()
wide_yby = pnl_wide.resample("Y").sum()
bh_yby   = pnl_bh.resample("Y").sum()

bdm1_yby.index = bdm1_yby.index.year
wide_yby.index = wide_yby.index.year
bh_yby.index   = bh_yby.index.year

yby = pd.DataFrame({
    "BDM+1": bdm1_yby,
    "Wide":  wide_yby,
    "BH":    bh_yby,
})
yby["BDM1_excess"] = yby["BDM+1"] - yby["BH"]

print()
print(yby.to_string(float_format="{:+.4f}".format))

n_bdm1_beats_bh   = (yby["BDM1_excess"] > 0).sum()
n_bdm1_beats_wide = (yby["BDM+1"] > yby["Wide"]).sum()
print(f"\n  BDM+1 > BH   in {n_bdm1_beats_bh}/{len(yby)} years")
print(f"  BDM+1 > Wide in {n_bdm1_beats_wide}/{len(yby)} years")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sub-period analysis
# ─────────────────────────────────────────────────────────────────────────────
sep("5. SUB-PERIOD ANALYSIS")

SUB_PERIODS = [
    ("1993-2003", "1993-01-01", "2003-12-31"),
    ("2004-2013", "2004-01-01", "2013-12-31"),
    ("2014-2024", "2014-01-01", "2024-12-31"),
]

print(f"\n  {'period':12} │ {'BDM+1 ret':>9} {'BDM+1 Sh':>9} {'BDM+1 DD':>9}"
      f" │ {'Wide Sh':>8} {'Wide DD':>8}"
      f" │ {'BH Sh':>6} {'BH DD':>7}")
print("  " + "─" * 90)

for label, s_date, e_date in SUB_PERIODS:
    mask = (pnl_bdm1_net.index >= s_date) & (pnl_bdm1_net.index <= e_date)
    b1 = pnl_bdm1_net[mask]
    w  = pnl_wide[mask]
    bh = pnl_bh[mask]
    print(f"  {label:12} │ {annualized_return(b1):>+9.4f} {sharpe_ratio(b1):>+9.3f} {max_drawdown(b1):>+9.3f}"
          f" │ {sharpe_ratio(w):>+8.3f} {max_drawdown(w):>+8.3f}"
          f" │ {sharpe_ratio(bh):>+6.3f} {max_drawdown(bh):>+7.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Monthly pattern of BDM+1 returns
# ─────────────────────────────────────────────────────────────────────────────
sep("6. MONTHLY PATTERN (BDM+1 return by calendar month)")

bdm1_daily = ret[bdm1_mask]
by_month = bdm1_daily.groupby(bdm1_daily.index.month)

print(f"\n  {'month':>5}  {'mean_ann':>9}  {'n':>4}  {'hit%':>5}  {'t':>6}  {'p':>7}")
print(f"  {'─'*5}  {'─'*9}  {'─'*4}  {'─'*5}  {'─'*6}  {'─'*7}")
for m, grp in by_month:
    mu = grp.mean() * 252
    h  = (grp > 0).mean() * 100
    t, p = ttest_mean(grp)
    bar = "█" * int(max(0, mu * 20))
    print(f"  {m:>5d}  {mu:>+9.4f}  {len(grp):>4d}  {h:>5.1f}  {t:>+6.2f}  {p:>7.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Drawdown comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("7. DRAWDOWN ANALYSIS")

def dd_stats(label: str, pnl: pd.Series) -> None:
    cum = pnl.cumsum()
    dd  = cum - cum.cummax()
    in_dd = False
    dd_start = None
    dds = []
    for dt, val in dd.items():
        if val < 0 and not in_dd:
            in_dd = True
            dd_start = dt
        elif val == 0 and in_dd:
            depth = dd.loc[dd_start:dt].min()
            dur   = (dd.loc[dd_start:dt] < 0).sum()
            dds.append((depth, dd_start, dt, dur))
            in_dd = False
    if in_dd and dd_start is not None:
        depth = dd.loc[dd_start:].min()
        dur   = (dd.loc[dd_start:] < 0).sum()
        dds.append((depth, dd_start, pnl.index[-1], dur))
    dds.sort(key=lambda x: x[0])

    print(f"\n  [{label}]")
    print(f"    Max DD: {dd.min():+.4f}   Avg DD: {dd[dd<0].mean():+.4f}   % in DD: {(dd<0).mean():.1%}")
    print(f"    Top-3 drawdowns:")
    for depth, start, end, dur in dds[:3]:
        print(f"      {depth:+.4f}  {start:%Y-%m-%d} → {end:%Y-%m-%d}  ({dur} days)")

dd_stats("BDM+1 only", pnl_bdm1_net)
dd_stats("Wide TOM",    pnl_wide)
dd_stats("Buy & Hold",  pnl_bh)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Losing streak analysis (BDM+1 = 1 trade/month → streak = consecutive months)
# ─────────────────────────────────────────────────────────────────────────────
sep("8. LOSING STREAK ANALYSIS (consecutive negative BDM+1 months)")

monthly_bdm1 = bdm1_daily.copy()
# Each BDM+1 day is one "trade" → consecutive negative trades
signs = (monthly_bdm1 > 0).astype(int)
streak = 0
max_streak = 0
streaks = []
for s in signs:
    if s == 0:  # losing
        streak += 1
    else:
        if streak > 0:
            streaks.append(streak)
            max_streak = max(max_streak, streak)
        streak = 0
if streak > 0:
    streaks.append(streak)
    max_streak = max(max_streak, streak)

print(f"\n  Total BDM+1 trades: {len(monthly_bdm1)}")
print(f"  Max consecutive losses: {max_streak}")
print(f"  Mean losing streak:     {np.mean(streaks):.1f}")
print(f"  P90 losing streak:      {np.percentile(streaks, 90):.0f}")
print(f"  Hit rate:               {(monthly_bdm1>0).mean():.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Summary
# ─────────────────────────────────────────────────────────────────────────────
sep("9. SUMMARY")

b1_sh   = sharpe_ratio(pnl_bdm1_net)
wide_sh = sharpe_ratio(pnl_wide)
bh_sh   = sharpe_ratio(pnl_bh)
b1_dd   = max_drawdown(pnl_bdm1_net)
wide_dd = max_drawdown(pnl_wide)
bh_dd   = max_drawdown(pnl_bh)
b1_ret  = annualized_return(pnl_bdm1_net)
wide_ret = annualized_return(pnl_wide)
bh_ret  = annualized_return(pnl_bh)

# Sub-period
recent_mask = (pnl_bdm1_net.index >= "2014-01-01")
b1_recent_sh = sharpe_ratio(pnl_bdm1_net[recent_mask])
w_recent_sh  = sharpe_ratio(pnl_wide[recent_mask])
bh_recent_sh = sharpe_ratio(pnl_bh[recent_mask])

print(f"""
  ┌───────────────────────┬────────────┬────────────┬────────────┐
  │                       │ BDM+1 only │ Wide TOM   │ Buy & Hold │
  ├───────────────────────┼────────────┼────────────┼────────────┤
  │ Full-period Sharpe    │ {b1_sh:>+9.3f}  │ {wide_sh:>+9.3f}  │ {bh_sh:>+9.3f}  │
  │ Full-period return    │ {b1_ret:>+9.2%}  │ {wide_ret:>+9.2%}  │ {bh_ret:>+9.2%}  │
  │ Full-period max DD    │ {b1_dd:>+9.3f}  │ {wide_dd:>+9.3f}  │ {bh_dd:>+9.3f}  │
  │ 2014-2024 Sharpe      │ {b1_recent_sh:>+9.3f}  │ {w_recent_sh:>+9.3f}  │ {bh_recent_sh:>+9.3f}  │
  │ Days in market        │     {len(bdm1_ret)/len(ret)*100:>4.1f}%  │     23.8%  │    100.0%  │
  └───────────────────────┴────────────┴────────────┴────────────┘

  【BDM+1 単独 vs Wide TOM】
    Sharpe:  BDM+1 {b1_sh:+.3f} vs Wide {wide_sh:+.3f} → {'BDM+1 が上回る' if b1_sh > wide_sh else 'Wide が上回る'}
    Max DD:  BDM+1 {b1_dd:+.3f} vs Wide {wide_dd:+.3f} → {'BDM+1 が浅い' if abs(b1_dd) < abs(wide_dd) else 'Wide が浅い'}
    Return:  BDM+1 {b1_ret:+.2%} vs Wide {wide_ret:+.2%} → {'BDM+1 が高い' if b1_ret > wide_ret else 'Wide が高い'}
    BDM+1 は保有が月 1 日だけ → 残り 95% の時間を他戦略に充当可能

  【BDM+1 vs Buy & Hold】
    Sharpe: {b1_sh:+.3f} vs {bh_sh:+.3f} → {'BDM+1 が上回る' if b1_sh > bh_sh else 'BH が上回る'}
    Return: {b1_ret:+.2%} vs {bh_ret:+.2%} → BH の方がリターンは大きい
    Max DD: {b1_dd:+.3f} vs {bh_dd:+.3f} → DD は {abs(bh_dd)/abs(b1_dd):.1f}× の改善

  【直近 10 年 (2014-2024)】
    BDM+1 Sharpe {b1_recent_sh:+.3f} vs BH {bh_recent_sh:+.3f}
    → {'BDM+1 が上回る' if b1_recent_sh > bh_recent_sh else 'BH が上回る'}

  【実運用候補として残るか】
""")

# Final judgment
if b1_sh > wide_sh and b1_sh > bh_sh and b1_recent_sh > bh_recent_sh:
    print("  → BDM+1 は Sharpe・DD・資本効率すべてで優位。実運用候補として採用。")
elif b1_sh > wide_sh and abs(b1_dd) < abs(wide_dd):
    print("  → BDM+1 は Wide TOM より効率的。")
    print("    ただし直近 10 年は BH に劣後 → 単独戦略としては弱い。")
    print("    「月 1 日の低β exposure + 残り時間を別戦略に使う基盤」として価値あり。")
    print("    研究継続: non-BDM+1 期間の戦略組み合わせを検証すべき。")
elif b1_sh > 0 and p_bdm1 < 0.05:
    print("  → BDM+1 効果は統計的に有意だが、Sharpe/DD で Wide に劣る。")
    print("    Wide TOM を主力候補とし、BDM+1 は追加フィルタとして検討。")
else:
    print("  → BDM+1 単独は実運用候補としては不十分。")

print("\nDone.")
