"""Phase 3: BDM+1 composite strategies.

Hold SPY on BDM+1 day, hold an alternative asset on all other days.

Strategies compared:
  A) BDM+1 + cash        (baseline)
  B) BDM+1 + TLT         (long-duration US Treasury)
  C) BDM+1 + SHY         (short-duration 1-3Y Treasury)
  D) Buy-and-hold SPY    (benchmark)
  E) Buy-and-hold 60/40  (SPY 60% / TLT 40%, monthly rebal)

Common period: 2002-08 → 2024-12 (TLT/SHY inception constrains this).
SPY-only comparisons use full period (1993-2024).

Usage
-----
    python scripts/04_composite.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import linregress

from tom.calendar.tom_window import bdm_position
from tom.data.fetcher import fetch
from tom.evaluation.metrics import (
    annualized_return,
    calmar_ratio,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    ttest_mean,
)

RESULTS_DIR = Path(__file__).parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Cost: SPY entry/exit each BDM+1 = 1 bps RT per month
# TLT/SHY: also switch in/out each month = 1 bps RT per transition
COST_RT_BPS = 1.0


def sep(t: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


def alpha_beta(strat: pd.Series, bench: pd.Series):
    idx = strat.index.intersection(bench.index)
    if len(idx) < 30:
        return np.nan, np.nan
    slope, intercept, *_ = linregress(bench.loc[idx].values, strat.loc[idx].values)
    return intercept * 252, slope


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load all data
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA")

spy_df = fetch("SPY")
tlt_df = fetch("TLT", start="2002-01-01")
shy_df = fetch("SHY", start="2002-01-01")

spy_ret = np.log(spy_df["Close"] / spy_df["Close"].shift(1)).dropna().rename("SPY")
tlt_ret = np.log(tlt_df["Close"] / tlt_df["Close"].shift(1)).dropna().rename("TLT")
shy_ret = np.log(shy_df["Close"] / shy_df["Close"].shift(1)).dropna().rename("SHY")

# Common period: all three available
common_idx = spy_ret.index.intersection(tlt_ret.index).intersection(shy_ret.index)
print(f"  Common period: {common_idx[0]:%Y-%m-%d} → {common_idx[-1]:%Y-%m-%d}  n={len(common_idx)}")

spy_c = spy_ret.loc[common_idx]
tlt_c = tlt_ret.loc[common_idx]
shy_c = shy_ret.loc[common_idx]

# BDM position on common index
bdm_pos = bdm_position(common_idx)
bdm1_mask = (bdm_pos == 1)
n_bdm1 = int(bdm1_mask.sum())
print(f"  BDM+1 days in common period: {n_bdm1}")

# Basic correlations
print(f"\n  [Daily return correlations]\n")
corr = pd.DataFrame({"SPY": spy_c, "TLT": tlt_c, "SHY": shy_c}).corr()
print(corr.to_string(float_format="{:+.3f}".format))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Build composite strategies
# ─────────────────────────────────────────────────────────────────────────────
sep("1. COMPOSITE STRATEGY CONSTRUCTION")

# Cost model:
#   On BDM+1 day: buy SPY (entry) + sell alt (exit) → pay half RT each
#   On BDM+2 day: sell SPY (exit) + buy alt (entry) → pay half RT each
#   Total: 2 full transitions per month = 2 × (COST_RT_BPS/2 + COST_RT_BPS/2) = 2 RT per month
#   But we charge per transition: each entry or exit = COST_RT_BPS / 2 / 10_000
# Simplification: 2 transitions per month → cost = COST_RT_BPS / 10_000 per transition × 2

transitions = bdm1_mask.astype(int).diff().abs().fillna(0)
cost_per_trans = COST_RT_BPS / 2.0 / 10_000
cost_series = transitions * cost_per_trans

# A) BDM+1 SPY + cash
pnl_A = spy_c.where(bdm1_mask, 0.0) - cost_series

# B) BDM+1 SPY + TLT
pnl_B = spy_c.where(bdm1_mask, tlt_c) - cost_series

# C) BDM+1 SPY + SHY
pnl_C = spy_c.where(bdm1_mask, shy_c) - cost_series

# D) Buy-and-hold SPY
pnl_D = spy_c.copy()

# E) 60/40 SPY/TLT buy-and-hold (static weights, no rebalance cost for fairness)
pnl_E = 0.6 * spy_c + 0.4 * tlt_c

strategies = {
    "A: BDM+1 + Cash": pnl_A,
    "B: BDM+1 + TLT":  pnl_B,
    "C: BDM+1 + SHY":  pnl_C,
    "D: SPY Buy&Hold":  pnl_D,
    "E: 60/40 SPY/TLT": pnl_E,
}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Full-period comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("2. FULL-PERIOD COMPARISON (2002-08 → 2024-12)")

rows = []
for label, pnl in strategies.items():
    a, b = alpha_beta(pnl, pnl_D)
    t, p = ttest_mean(pnl)
    corr_spy = pnl.corr(pnl_D)
    rows.append({
        "label":     label,
        "ann_ret":   annualized_return(pnl),
        "sharpe":    sharpe_ratio(pnl),
        "max_dd":    max_drawdown(pnl),
        "calmar":    calmar_ratio(pnl),
        "hit_%":     hit_rate(pnl) * 100,
        "ann_vol":   pnl.std() * np.sqrt(252),
        "alpha":     a,
        "beta":      b,
        "corr_spy":  corr_spy,
    })

df = pd.DataFrame(rows)

print(f"""
  ┌─────────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
  │ Metric              │ BDM+Cash │ BDM+TLT  │ BDM+SHY  │ SPY B&H  │ 60/40    │
  ├─────────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤""")

for metric, fmt_fn in [
    ("ann_ret",  lambda v: f"{v:>+7.2%}"),
    ("sharpe",   lambda v: f"{v:>+7.3f}"),
    ("max_dd",   lambda v: f"{v:>+7.3f}"),
    ("calmar",   lambda v: f"{v:>+7.3f}"),
    ("hit_%",    lambda v: f"{v:>6.1f}%"),
    ("ann_vol",  lambda v: f"{v:>7.2%}"),
    ("alpha",    lambda v: f"{v:>+7.4f}"),
    ("beta",     lambda v: f"{v:>+7.3f}"),
    ("corr_spy", lambda v: f"{v:>+7.3f}"),
]:
    name = metric.replace("_", " ").title()
    vals = "  │  ".join(fmt_fn(df.iloc[i][metric]) for i in range(5))
    print(f"  │ {name:19} │  {vals}  │")

print(f"  └─────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┘")

df.to_csv(RESULTS_DIR / "composite_summary.csv", index=False, float_format="%.4f")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sub-period analysis
# ─────────────────────────────────────────────────────────────────────────────
sep("3. SUB-PERIOD ANALYSIS")

SUB_PERIODS = [
    ("2002-2007", "2002-08-01", "2007-12-31"),
    ("2008-2013", "2008-01-01", "2013-12-31"),
    ("2014-2019", "2014-01-01", "2019-12-31"),
    ("2020-2024", "2020-01-01", "2024-12-31"),
]

for section_label, section_metric in [("Net Sharpe", "sharpe"), ("Max DD", "max_dd"), ("Ann Return", "ann_ret")]:
    print(f"\n  [{section_label}]\n")
    header = f"  {'period':12}" + "".join(f" {lab[:11]:>12}" for lab in strategies.keys())
    print(header)
    print("  " + "─" * len(header))
    for label, s_date, e_date in SUB_PERIODS:
        mask = (common_idx >= s_date) & (common_idx <= e_date)
        vals = []
        for sname, pnl in strategies.items():
            sub = pnl.loc[mask]
            if section_metric == "sharpe":
                vals.append(sharpe_ratio(sub))
            elif section_metric == "max_dd":
                vals.append(max_drawdown(sub))
            else:
                vals.append(annualized_return(sub))
        row_str = f"  {label:12}" + "".join(f" {v:>+12.3f}" for v in vals)
        print(row_str)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Year-by-year
# ─────────────────────────────────────────────────────────────────────────────
sep("4. YEAR-BY-YEAR")

yby = {}
for label, pnl in strategies.items():
    short = label.split(":")[0].strip()
    y = pnl.resample("Y").sum()
    y.index = y.index.year
    yby[short] = y

yby_df = pd.DataFrame(yby)
print()
print(yby_df.to_string(float_format="{:+.4f}".format))

# How often does each composite beat SPY B&H?
for col in ["A", "B", "C", "E"]:
    n_beat = (yby_df[col] > yby_df["D"]).sum()
    print(f"  {col} beats D (SPY B&H) in {n_beat}/{len(yby_df)} years")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Drawdown comparison
# ─────────────────────────────────────────────────────────────────────────────
sep("5. DRAWDOWN ANALYSIS")

for label, pnl in strategies.items():
    cum = pnl.cumsum()
    dd  = cum - cum.cummax()

    # Find top-3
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

    print(f"\n  [{label}]  max DD={dd.min():+.4f}  avg DD={dd[dd<0].mean():+.4f}")
    for depth, start, end, dur in dds[:3]:
        print(f"    {depth:+.4f}  {start:%Y-%m-%d} → {end:%Y-%m-%d}  ({dur} days)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 2022 stress test (stock-bond simultaneous drawdown)
# ─────────────────────────────────────────────────────────────────────────────
sep("6. 2022 STRESS TEST (stock-bond simultaneous decline)")

mask_2022 = (common_idx >= "2022-01-01") & (common_idx <= "2022-12-31")

print(f"\n  2022 annual return:")
for label, pnl in strategies.items():
    r22 = pnl.loc[mask_2022].sum()
    dd22 = max_drawdown(pnl.loc[mask_2022])
    print(f"    {label:22}  return={r22:+.4f}  max_dd={dd22:+.4f}")

print(f"\n  (2022: SPY −20%, TLT −31% → stock-bond correlation turned positive)")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Monthly heatmap for best composite
# ─────────────────────────────────────────────────────────────────────────────
sep("7. MONTHLY HEATMAP (BDM+1 + TLT)")

monthly = pnl_B.resample("M").sum()
pivot = pd.DataFrame({
    "year":   monthly.index.year,
    "month":  monthly.index.month,
    "return": monthly.values,
})
pivot = pivot.pivot(index="year", columns="month", values="return")
pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]
header = f"{'':>5} " + "".join(f" {m:>6}" for m in pivot.columns)
print("\n  " + header)
print("  " + "-" * len(header))
for yr, row in pivot.iterrows():
    ytd = row.sum()
    cells = "".join(f" {v*100:>+5.1f}%" if not np.isnan(v) else "   nan" for v in row)
    print(f"  {yr:>5}{cells}  | {ytd*100:>+5.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Summary
# ─────────────────────────────────────────────────────────────────────────────
sep("8. SUMMARY & VERDICT")

b_sh  = sharpe_ratio(pnl_B)
a_sh  = sharpe_ratio(pnl_A)
d_sh  = sharpe_ratio(pnl_D)
e_sh  = sharpe_ratio(pnl_E)
b_dd  = max_drawdown(pnl_B)
d_dd  = max_drawdown(pnl_D)
b_ret = annualized_return(pnl_B)
d_ret = annualized_return(pnl_D)
b_cal = calmar_ratio(pnl_B)
d_cal = calmar_ratio(pnl_D)

# Recent period
recent = common_idx >= "2014-01-01"
b_r_sh = sharpe_ratio(pnl_B[recent])
d_r_sh = sharpe_ratio(pnl_D[recent])
b_r_dd = max_drawdown(pnl_B[recent])
d_r_dd = max_drawdown(pnl_D[recent])

a_vs_b = "BDM+1+TLT" if b_sh > a_sh else "BDM+1+Cash"

print(f"""
  ┌─────────────────────────────┬────────────┬────────────┬────────────┐
  │                             │ BDM+1+TLT  │ SPY B&H    │ 60/40      │
  ├─────────────────────────────┼────────────┼────────────┼────────────┤
  │ Full-period Sharpe          │ {b_sh:>+9.3f}  │ {d_sh:>+9.3f}  │ {e_sh:>+9.3f}  │
  │ Full-period return          │ {b_ret:>+9.2%}  │ {d_ret:>+9.2%}  │ {annualized_return(pnl_E):>+9.2%}  │
  │ Full-period max DD          │ {b_dd:>+9.3f}  │ {d_dd:>+9.3f}  │ {max_drawdown(pnl_E):>+9.3f}  │
  │ Calmar                      │ {b_cal:>+9.3f}  │ {d_cal:>+9.3f}  │ {calmar_ratio(pnl_E):>+9.3f}  │
  │ 2014-2024 Sharpe            │ {b_r_sh:>+9.3f}  │ {d_r_sh:>+9.3f}  │ {sharpe_ratio(pnl_E[recent]):>+9.3f}  │
  │ 2014-2024 max DD            │ {b_r_dd:>+9.3f}  │ {d_r_dd:>+9.3f}  │ {max_drawdown(pnl_E[recent]):>+9.3f}  │
  │ Corr with SPY               │ {pnl_B.corr(pnl_D):>+9.3f}  │    +1.000  │ {pnl_E.corr(pnl_D):>+9.3f}  │
  └─────────────────────────────┴────────────┴────────────┴────────────┘

  【Q1: BDM+1+TLT は BDM+1+Cash より改善したか】
    Cash Sharpe:  {a_sh:+.3f}   TLT Sharpe:  {b_sh:+.3f}
    → {a_vs_b} が {'Sharpe で上回る' if b_sh > a_sh else 'Sharpe で上回る'}
    非保有期間に TLT を入れることで {'改善' if b_sh > a_sh else '改善せず'}

  【Q2: SPY Buy&Hold と比べて実運用候補になるか】
    BDM+1+TLT Sharpe {b_sh:+.3f} vs SPY B&H {d_sh:+.3f} → {'上回る' if b_sh > d_sh else '下回る'}
    BDM+1+TLT max DD {b_dd:+.3f} vs SPY B&H {d_dd:+.3f} → DD {abs(d_dd)/abs(b_dd):.1f}× 改善
    BDM+1+TLT Calmar {b_cal:+.3f} vs SPY B&H {d_cal:+.3f} → {'上回る' if b_cal > d_cal else '下回る'}

  【Q3: 60/40 と比べてどうか】
    BDM+1+TLT Sharpe {b_sh:+.3f} vs 60/40 {e_sh:+.3f} → {'上回る' if b_sh > e_sh else '下回る'}
    BDM+1+TLT max DD {b_dd:+.3f} vs 60/40 {max_drawdown(pnl_E):+.3f}

  【Q4: 直近 10 年 (2014-2024)】
    BDM+1+TLT Sharpe {b_r_sh:+.3f} vs SPY B&H {d_r_sh:+.3f}

  【テーマ継続判定】
""")

if b_sh > d_sh and b_r_sh > d_r_sh:
    print("  → 全期間・直近ともに SPY B&H を上回る。実運用候補として採用。")
elif b_sh > d_sh or b_cal > d_cal:
    print("  → Sharpe or Calmar で SPY B&H を上回るが一部期間で劣後。")
    print("    研究継続: 金利環境別のパフォーマンス検証が必要。")
elif abs(b_dd) < abs(d_dd) * 0.5:
    print("  → Sharpe は劣後するが DD を大幅に抑制。")
    print("    「DD 管理重視の投資家」向けに価値あり。研究継続。")
else:
    print("  → 見送り。TOM 効果の縮小 + 2022 型の stock-bond 同時下落リスクで優位性なし。")

print("\nDone.")
