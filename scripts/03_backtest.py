"""Phase 2: TOM backtest — SPY primary, QQQ comparison, IWM/1306.T summary.

Usage
-----
    python scripts/03_backtest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd

from tom.backtest.engine import tom_backtest
from tom.data.fetcher import TICKERS, fetch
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


def sep(t: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA")
spy = fetch("SPY")
qqq = fetch("QQQ")
iwm = fetch("IWM")
topix = fetch("1306.T")
print(f"  SPY: {spy.index[0]:%Y-%m-%d} → {spy.index[-1]:%Y-%m-%d}  n={len(spy)}")
print(f"  QQQ: {qqq.index[0]:%Y-%m-%d} → {qqq.index[-1]:%Y-%m-%d}  n={len(qqq)}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Window comparison (SPY) — find optimal
# ─────────────────────────────────────────────────────────────────────────────
sep("1. WINDOW COMPARISON (SPY, cost=1bps RT)")

WINDOWS = [
    ("Narrow",  1, 2),
    ("Base",    1, 3),
    ("Wide",    2, 3),
    ("Wide+",   2, 4),
    ("XWide",   3, 4),
]

print(f"\n  {'name':8} {'b':>2} {'a':>2}  {'ann_ret':>8} {'sharpe':>7} "
      f"{'max_dd':>7} {'calmar':>7} {'hit%':>5} {'tom%':>5} {'cost%':>6} {'p_val':>7}")
print("  " + "─" * 80)

window_results = {}
for name, b, a in WINDOWS:
    r = tom_backtest(spy, before=b, after=a, cost_rt_bps=1.0)
    s = r["stats"]
    print(f"  {name:8} {b:>2} {a:>2}  {s['tom_ann_ret']:>+8.4f} {s['tom_sharpe']:>+7.3f} "
          f"{s['tom_max_dd']:>+7.3f} {s['tom_calmar']:>+7.3f} {s['tom_hit_%']:>5.1f} "
          f"{s['tom_frac']*100:>5.1f} {s['ann_cost_%']:>6.2f} {s['tom_p_value']:>7.4f}")
    window_results[name] = r

# BH baseline
bh_s = window_results["Base"]["stats"]
print(f"\n  {'BH':8} {'':>2} {'':>2}  {bh_s['bh_ann_ret']:>+8.4f} {bh_s['bh_sharpe']:>+7.3f} "
      f"{bh_s['bh_max_dd']:>+7.3f} {bh_s['bh_calmar']:>+7.3f} {bh_s['bh_hit_%']:>5.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cost sensitivity (SPY, Wide window)
# ─────────────────────────────────────────────────────────────────────────────
sep("2. COST SENSITIVITY (SPY, Wide window)")

print(f"\n  {'RT_bps':>6}  {'ann_ret':>8} {'sharpe':>7} {'ann_cost%':>9}")
print("  " + "─" * 40)
for cost in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
    r = tom_backtest(spy, before=2, after=3, cost_rt_bps=cost)
    s = r["stats"]
    print(f"  {cost:>6.1f}  {s['tom_ann_ret']:>+8.4f} {s['tom_sharpe']:>+7.3f} {s['ann_cost_%']:>+9.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. SPY detailed — Wide window, 1bps RT
# ─────────────────────────────────────────────────────────────────────────────
sep("3. SPY DETAILED RESULTS (Wide: before=2, after=3, cost=1bps)")

r_spy = tom_backtest(spy, before=2, after=3, cost_rt_bps=1.0)
pnl_tom = r_spy["pnl_tom"]
pnl_bh  = r_spy["pnl_bh"]
flag    = r_spy["flag"]
s       = r_spy["stats"]

print(f"""
  ┌─────────────────────────┬────────────┬────────────┐
  │ Metric                  │ TOM long   │ Buy & Hold │
  ├─────────────────────────┼────────────┼────────────┤
  │ Ann return              │ {s['tom_ann_ret']:>+9.2%}  │ {s['bh_ann_ret']:>+9.2%}  │
  │ Sharpe                  │ {s['tom_sharpe']:>+9.3f}  │ {s['bh_sharpe']:>+9.3f}  │
  │ Max DD                  │ {s['tom_max_dd']:>+9.3f}  │ {s['bh_max_dd']:>+9.3f}  │
  │ Calmar                  │ {s['tom_calmar']:>+9.3f}  │ {s['bh_calmar']:>+9.3f}  │
  │ Hit rate (hold days)    │ {s['tom_hit_%']:>8.1f}%  │ {s['bh_hit_%']:>8.1f}%  │
  │ Days in market          │ {s['tom_frac']*100:>8.1f}%  │    100.0%  │
  │ Ann cost                │ {s['ann_cost_%']:>8.2f}%  │     0.00%  │
  │ Round-trips             │ {s['n_roundtrips']:>9d}  │         0  │
  │ t-stat (TOM days)       │ {s['tom_t_stat']:>+9.2f}  │            │
  │ p-value                 │ {s['tom_p_value']:>9.4f}  │            │
  └─────────────────────────┴────────────┴────────────┘
""")

# ── 3a. Year-by-year ──
print("  [Year-by-year]\n")
tom_yby = pnl_tom.resample("Y").sum()
bh_yby  = pnl_bh.resample("Y").sum()
tom_yby.index = tom_yby.index.year
bh_yby.index  = bh_yby.index.year

# Also compute annual Sharpe
tom_sh_yby = pnl_tom.resample("Y").apply(lambda x: sharpe_ratio(x) if len(x) > 50 else np.nan)
bh_sh_yby  = pnl_bh.resample("Y").apply(lambda x: sharpe_ratio(x) if len(x) > 50 else np.nan)
tom_sh_yby.index = tom_sh_yby.index.year
bh_sh_yby.index  = bh_sh_yby.index.year

yby = pd.DataFrame({
    "TOM_ret": tom_yby,
    "BH_ret":  bh_yby,
    "excess":  tom_yby - bh_yby,
    "TOM_Sh":  tom_sh_yby,
    "BH_Sh":   bh_sh_yby,
})
print(yby.to_string(float_format="{:+.4f}".format))

n_outperform = (yby["excess"] > 0).sum()
print(f"\n  TOM outperforms BH in {n_outperform}/{len(yby)} years")

# ── 3b. Monthly seasonality ──
print("\n  [Monthly seasonality — TOM mean daily return × 252]\n")
tom_daily = pnl_tom[flag]
monthly_mean = tom_daily.groupby(tom_daily.index.month).mean() * 252
for m, v in monthly_mean.items():
    bar = "█" * int(max(0, v * 80))
    print(f"    {m:>2}月  {v:+.4f}  {bar}")

# ── 3c. Monthly heatmap ──
print("\n  [Monthly net return heatmap]\n")
monthly = pnl_tom.resample("M").sum()
pivot = pd.DataFrame({
    "year":   monthly.index.year,
    "month":  monthly.index.month,
    "return": monthly.values,
})
pivot = pivot.pivot(index="year", columns="month", values="return")
pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]
header = f"{'':>5} " + "".join(f" {m:>6}" for m in pivot.columns)
print("  " + header)
print("  " + "-" * len(header))
for yr, row in pivot.iterrows():
    ytd = row.sum()
    cells = "".join(f" {v*100:>+5.1f}%" if not np.isnan(v) else "   nan" for v in row)
    print(f"  {yr:>5}{cells}  | {ytd*100:>+5.1f}%")

# ── 3d. Drawdown analysis ──
print("\n  [Drawdown analysis]\n")
cum_tom = pnl_tom.cumsum()
dd_tom  = cum_tom - cum_tom.cummax()
cum_bh  = pnl_bh.cumsum()
dd_bh   = cum_bh - cum_bh.cummax()

print(f"    {'':20} {'TOM':>10} {'BH':>10}")
print(f"    {'Max DD':20} {dd_tom.min():>+10.4f} {dd_bh.min():>+10.4f}")
print(f"    {'Avg DD':20} {dd_tom[dd_tom<0].mean():>+10.4f} {dd_bh[dd_bh<0].mean():>+10.4f}")
print(f"    {'% time in DD':20} {(dd_tom<0).mean()*100:>9.1f}% {(dd_bh<0).mean()*100:>9.1f}%")

# Top-5 drawdowns
def top_drawdowns(pnl: pd.Series, n: int = 5):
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
    return dds[:n]

print("\n    Top-5 drawdowns (TOM):")
for depth, start, end, dur in top_drawdowns(pnl_tom):
    print(f"      {depth:+.4f}  {start:%Y-%m-%d} → {end:%Y-%m-%d}  ({dur} days)")

print("\n    Top-5 drawdowns (BH):")
for depth, start, end, dur in top_drawdowns(pnl_bh):
    print(f"      {depth:+.4f}  {start:%Y-%m-%d} → {end:%Y-%m-%d}  ({dur} days)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Sub-period deep dive (SPY)
# ─────────────────────────────────────────────────────────────────────────────
sep("4. SUB-PERIOD ANALYSIS (SPY, Wide, 1bps)")

SUB_PERIODS = [
    ("1993-2003", "1993-01-01", "2003-12-31"),
    ("2004-2013", "2004-01-01", "2013-12-31"),
    ("2014-2024", "2014-01-01", "2024-12-31"),
]

print(f"\n  {'period':12} {'TOM_ret':>8} {'BH_ret':>8} {'TOM_Sh':>7} {'BH_Sh':>7} "
      f"{'TOM_DD':>7} {'BH_DD':>7} {'TOM_Calmar':>10}")
print("  " + "─" * 85)

for label, s_date, e_date in SUB_PERIODS:
    mask = (pnl_tom.index >= s_date) & (pnl_tom.index <= e_date)
    t_sub = pnl_tom[mask]
    b_sub = pnl_bh[mask]
    print(f"  {label:12} {annualized_return(t_sub):>+8.4f} {annualized_return(b_sub):>+8.4f} "
          f"{sharpe_ratio(t_sub):>+7.3f} {sharpe_ratio(b_sub):>+7.3f} "
          f"{max_drawdown(t_sub):>+7.3f} {max_drawdown(b_sub):>+7.3f} "
          f"{calmar_ratio(t_sub):>+10.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. QQQ comparison (concise)
# ─────────────────────────────────────────────────────────────────────────────
sep("5. QQQ COMPARISON (Wide, 1bps)")

r_qqq = tom_backtest(qqq, before=2, after=3, cost_rt_bps=1.0)
sq = r_qqq["stats"]

print(f"""
  ┌─────────────────────────┬────────────┬────────────┐
  │ Metric                  │ TOM long   │ Buy & Hold │
  ├─────────────────────────┼────────────┼────────────┤
  │ Ann return              │ {sq['tom_ann_ret']:>+9.2%}  │ {sq['bh_ann_ret']:>+9.2%}  │
  │ Sharpe                  │ {sq['tom_sharpe']:>+9.3f}  │ {sq['bh_sharpe']:>+9.3f}  │
  │ Max DD                  │ {sq['tom_max_dd']:>+9.3f}  │ {sq['bh_max_dd']:>+9.3f}  │
  │ Calmar                  │ {sq['tom_calmar']:>+9.3f}  │ {sq['bh_calmar']:>+9.3f}  │
  │ Days in market          │ {sq['tom_frac']*100:>8.1f}%  │    100.0%  │
  └─────────────────────────┴────────────┴────────────┘
""")

# QQQ year-by-year (concise)
pnl_q = r_qqq["pnl_tom"]
pnl_qbh = r_qqq["pnl_bh"]
q_yby = pd.DataFrame({
    "TOM": pnl_q.resample("Y").sum(),
    "BH":  pnl_qbh.resample("Y").sum(),
})
q_yby.index = q_yby.index.year
q_yby["excess"] = q_yby["TOM"] - q_yby["BH"]
print("  Year-by-year:")
print(q_yby.to_string(float_format="{:+.4f}".format))
print(f"\n  QQQ TOM outperforms in {(q_yby['excess']>0).sum()}/{len(q_yby)} years")

# QQQ sub-periods
print(f"\n  QQQ sub-periods:")
for label, s_date, e_date in [("2000-2013","2000-01-01","2013-12-31"),
                                ("2014-2024","2014-01-01","2024-12-31")]:
    mask = (pnl_q.index >= s_date) & (pnl_q.index <= e_date)
    print(f"    {label:12}  TOM Sh={sharpe_ratio(pnl_q[mask]):+.3f}  BH Sh={sharpe_ratio(pnl_qbh[mask]):+.3f}"
          f"  TOM DD={max_drawdown(pnl_q[mask]):+.3f}  BH DD={max_drawdown(pnl_qbh[mask]):+.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. IWM & 1306.T summary
# ─────────────────────────────────────────────────────────────────────────────
sep("6. IWM & 1306.T SUMMARY (Wide, 1bps)")

for ticker, prices in [("IWM", iwm), ("1306.T", topix)]:
    r = tom_backtest(prices, before=2, after=3, cost_rt_bps=1.0 if ticker != "1306.T" else 3.0)
    sx = r["stats"]
    print(f"  {ticker:8}  TOM: ret={sx['tom_ann_ret']:+.4f} Sh={sx['tom_sharpe']:+.3f} DD={sx['tom_max_dd']:+.3f}"
          f"  BH: ret={sx['bh_ann_ret']:+.4f} Sh={sx['bh_sharpe']:+.3f} DD={sx['bh_max_dd']:+.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Verdict
# ─────────────────────────────────────────────────────────────────────────────
sep("7. VERDICT")

# Key metrics for judgment
spy_full = r_spy["stats"]
recent_mask = (pnl_tom.index >= "2014-01-01")
recent_tom_sh = sharpe_ratio(pnl_tom[recent_mask])
recent_bh_sh  = sharpe_ratio(pnl_bh[recent_mask])
recent_tom_dd = max_drawdown(pnl_tom[recent_mask])
recent_bh_dd  = max_drawdown(pnl_bh[recent_mask])
recent_tom_ret = annualized_return(pnl_tom[recent_mask])
recent_bh_ret  = annualized_return(pnl_bh[recent_mask])

dd_improvement = (spy_full["bh_max_dd"] - spy_full["tom_max_dd"]) / abs(spy_full["bh_max_dd"]) * 100

print(f"""
  【Full period (1993-2024)】
  TOM: Sharpe {spy_full['tom_sharpe']:+.3f}  ret {spy_full['tom_ann_ret']:+.2%}  DD {spy_full['tom_max_dd']:+.3f}
  BH:  Sharpe {spy_full['bh_sharpe']:+.3f}  ret {spy_full['bh_ann_ret']:+.2%}  DD {spy_full['bh_max_dd']:+.3f}
  → TOM Sharpe は BH の {spy_full['tom_sharpe']/spy_full['bh_sharpe']:.1f}× (32年間)
  → DD 改善: {dd_improvement:+.0f}% (TOM {spy_full['tom_max_dd']:+.3f} vs BH {spy_full['bh_max_dd']:+.3f})

  【直近 10 年 (2014-2024)】
  TOM: Sharpe {recent_tom_sh:+.3f}  ret {recent_tom_ret:+.2%}  DD {recent_tom_dd:+.3f}
  BH:  Sharpe {recent_bh_sh:+.3f}  ret {recent_bh_ret:+.2%}  DD {recent_bh_dd:+.3f}
  → 直近 10 年で TOM Sharpe ({recent_tom_sh:+.3f}) は BH ({recent_bh_sh:+.3f}) を {'上回る' if recent_tom_sh > recent_bh_sh else '下回る'}

  【判定チェックリスト】
  ✓/✗  Full-period TOM Sharpe > BH:       {'✓' if spy_full['tom_sharpe'] > spy_full['bh_sharpe'] else '✗'} ({spy_full['tom_sharpe']:+.3f} vs {spy_full['bh_sharpe']:+.3f})
  ✓/✗  Recent TOM Sharpe > BH:            {'✓' if recent_tom_sh > recent_bh_sh else '✗'} ({recent_tom_sh:+.3f} vs {recent_bh_sh:+.3f})
  ✓/✗  TOM max DD shallower than BH:      {'✓' if abs(spy_full['tom_max_dd']) < abs(spy_full['bh_max_dd']) else '✗'}
  ✓/✗  TOM ann return > 0 (net):          {'✓' if spy_full['tom_ann_ret'] > 0 else '✗'}
  ✓/✗  TOM p-value < 0.05:               {'✓' if spy_full['tom_p_value'] < 0.05 else '✗'} (p={spy_full['tom_p_value']:.4f})
  ✓/✗  QQQ TOM Sharpe > QQQ BH:          {'✓' if sq['tom_sharpe'] > sq['bh_sharpe'] else '✗'} ({sq['tom_sharpe']:+.3f} vs {sq['bh_sharpe']:+.3f})
  ✓/✗  Annual cost < 1%:                  {'✓' if spy_full['ann_cost_%'] < 1 else '✗'} ({spy_full['ann_cost_%']:.2f}%)

  【暫定判定】
""")

# Auto-judgment
n_pass = sum([
    spy_full['tom_sharpe'] > spy_full['bh_sharpe'],
    recent_tom_sh > recent_bh_sh,
    abs(spy_full['tom_max_dd']) < abs(spy_full['bh_max_dd']),
    spy_full['tom_ann_ret'] > 0,
    spy_full['tom_p_value'] < 0.05,
    sq['tom_sharpe'] > sq['bh_sharpe'],
    spy_full['ann_cost_%'] < 1,
])

if n_pass >= 6:
    verdict = "実運用候補として採用"
    detail = "Phase 3 (ロバストネス検証) に進行"
elif n_pass >= 4:
    verdict = "研究継続"
    detail = "直近10年の弱さを追加検証すべき"
else:
    verdict = "見送り"
    detail = "TOM効果が現在は消滅した可能性"

print(f"  {n_pass}/7 基準通過 → {verdict}")
print(f"  → {detail}")

print("\nDone.")
