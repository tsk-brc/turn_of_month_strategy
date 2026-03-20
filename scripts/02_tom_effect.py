"""Step 2: Turn-of-Month effect — go/no-go gate.

For each of 4 markets (SPY, QQQ, IWM, 1306.T):
  - Split daily returns into TOM vs non-TOM
  - Report conditional mean, vol, Sharpe, hit rate, t-test
  - Test multiple window widths

Go/no-go criteria:
  ✓ SPY TOM mean > 0 with p < 0.10
  ✓ At least 3 of 4 markets show TOM mean > 0
  ✓ TOM Sharpe > buy-hold Sharpe for SPY (same period)
  ✓ 2013-2024 sub-period: SPY TOM mean > 0

If ANY criterion fails → print NO-GO and stop.

Usage
-----
    python scripts/02_tom_effect.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from tom.data.fetcher import TICKERS, fetch_all
from tom.calendar.tom_window import bdm_position, make_tom_flag
from tom.evaluation.metrics import (
    annualized_return,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
    ttest_mean,
)


def sep(t: str, w: int = 70) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load data
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA")

data = fetch_all(start="1993-01-01", end="2024-12-31")

# Compute log returns
returns: dict[str, pd.Series] = {}
for ticker in TICKERS:
    c = data[ticker]["Close"]
    r = np.log(c / c.shift(1)).dropna()
    returns[ticker] = r
    print(f"  {ticker:8}  {r.index[0]:%Y-%m-%d} → {r.index[-1]:%Y-%m-%d}  n={len(r)}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. BDM position profile (SPY)
# ─────────────────────────────────────────────────────────────────────────────
sep("1. BDM POSITION PROFILE (SPY)")

spy_ret = returns["SPY"]
bdm_pos = bdm_position(spy_ret.index)

print("\n  Mean daily return by BDM position (SPY, annualised)\n")
print(f"  {'BDM':>5}  {'mean_ann':>10}  {'n':>6}  {'hit_%':>6}")
print(f"  {'─'*5}  {'─'*10}  {'─'*6}  {'─'*6}")
for pos in range(-10, 11):
    mask = bdm_pos == pos
    if mask.sum() < 10:
        continue
    r = spy_ret[mask]
    mu = r.mean() * 252
    h  = (r > 0).mean() * 100
    bar = "█" * int(max(0, mu * 200))
    print(f"  {pos:>+5d}  {mu:>+10.4f}  {len(r):>6d}  {h:>5.1f}%  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. TOM vs non-TOM conditional returns (4 markets × 3 windows)
# ─────────────────────────────────────────────────────────────────────────────
sep("2. TOM vs NON-TOM CONDITIONAL RETURNS")

WINDOWS = {
    "Narrow (BDM0 + 2after)":  dict(before=1, after=2),
    "Base   (BDM0 + 3after)":  dict(before=1, after=3),
    "Wide   (BDM-1,0 + 3after)": dict(before=2, after=3),
}

results_rows = []

for wname, wparams in WINDOWS.items():
    print(f"\n  ── {wname}  (before={wparams['before']}, after={wparams['after']}) ──\n")
    header = (f"  {'ticker':8}  {'TOM_ann':>9}  {'nonTOM_ann':>10}  "
              f"{'TOM_Sharpe':>10}  {'nonTOM_Sh':>10}  "
              f"{'TOM_hit%':>8}  {'n_TOM':>6}  {'n_nonTOM':>8}  "
              f"{'t_stat':>7}  {'p_val':>7}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for ticker in TICKERS:
        r = returns[ticker]
        flag = make_tom_flag(r.index, **wparams)

        tom     = r[flag]
        non_tom = r[~flag]

        tom_ann    = annualized_return(tom)
        nontom_ann = annualized_return(non_tom)
        tom_sh     = sharpe_ratio(tom)
        nontom_sh  = sharpe_ratio(non_tom)
        tom_hit    = hit_rate(tom) * 100
        t, p       = ttest_mean(tom)

        # Full period buy-and-hold Sharpe for comparison
        bh_sh = sharpe_ratio(r)

        print(f"  {ticker:8}  {tom_ann:>+9.4f}  {nontom_ann:>+10.4f}  "
              f"{tom_sh:>+10.3f}  {nontom_sh:>+10.3f}  "
              f"{tom_hit:>7.1f}%  {len(tom):>6d}  {len(non_tom):>8d}  "
              f"{t:>+7.2f}  {p:>7.4f}")

        results_rows.append({
            "window":       wname,
            "ticker":       ticker,
            "tom_ann_ret":  tom_ann,
            "nontom_ann_ret": nontom_ann,
            "tom_sharpe":   tom_sh,
            "nontom_sharpe": nontom_sh,
            "bh_sharpe":    bh_sh,
            "tom_hit_%":    tom_hit,
            "n_tom":        len(tom),
            "n_nontom":     len(non_tom),
            "t_stat":       t,
            "p_value":      p,
        })


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sub-period stability (SPY, Base window)
# ─────────────────────────────────────────────────────────────────────────────
sep("3. SUB-PERIOD STABILITY (SPY, Base window)")

spy_ret = returns["SPY"]
flag_base = make_tom_flag(spy_ret.index, before=1, after=3)

SUB_PERIODS = [
    ("1993-2003", "1993-01-01", "2003-12-31"),
    ("2004-2013", "2004-01-01", "2013-12-31"),
    ("2014-2024", "2014-01-01", "2024-12-31"),
]

print(f"\n  {'period':12}  {'TOM_ann':>9}  {'nonTOM_ann':>10}  "
      f"{'TOM_Sharpe':>10}  {'BH_Sharpe':>9}  {'t_stat':>7}  {'p_val':>7}  {'n_TOM':>6}")
print("  " + "─" * 80)

sub_results = []
for label, s, e in SUB_PERIODS:
    mask_period = (spy_ret.index >= s) & (spy_ret.index <= e)
    r_sub = spy_ret[mask_period]
    f_sub = flag_base.reindex(r_sub.index).fillna(False)

    tom_sub = r_sub[f_sub]
    non_sub = r_sub[~f_sub]
    t, p    = ttest_mean(tom_sub)
    bh_sh   = sharpe_ratio(r_sub)

    print(f"  {label:12}  {annualized_return(tom_sub):>+9.4f}  {annualized_return(non_sub):>+10.4f}  "
          f"{sharpe_ratio(tom_sub):>+10.3f}  {bh_sh:>+9.3f}  {t:>+7.2f}  {p:>7.4f}  {len(tom_sub):>6d}")

    sub_results.append({
        "period": label,
        "tom_ann": annualized_return(tom_sub),
        "tom_sharpe": sharpe_ratio(tom_sub),
        "bh_sharpe": bh_sh,
        "t_stat": t,
        "p_value": p,
    })


# ─────────────────────────────────────────────────────────────────────────────
# 4. Year-by-year (SPY, Base window)
# ─────────────────────────────────────────────────────────────────────────────
sep("4. YEAR-BY-YEAR TOM MEAN RETURN (SPY, Base window)")

tom_daily = spy_ret[flag_base]
yby = tom_daily.resample("Y").mean().mul(252)
yby.index = yby.index.year

bh_yby = spy_ret.resample("Y").mean().mul(252)
bh_yby.index = bh_yby.index.year

yby_df = pd.DataFrame({"TOM_ann": yby, "BH_ann": bh_yby})
yby_df["excess"] = yby_df["TOM_ann"] - yby_df["BH_ann"]

print()
print(yby_df.to_string(float_format="{:+.4f}".format))
n_positive = (yby_df["TOM_ann"] > 0).sum()
n_outperform = (yby_df["excess"] > 0).sum()
print(f"\n  TOM ann > 0 in {n_positive}/{len(yby_df)} years")
print(f"  TOM > BH    in {n_outperform}/{len(yby_df)} years")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GO / NO-GO JUDGMENT
# ─────────────────────────────────────────────────────────────────────────────
sep("5. GO / NO-GO JUDGMENT")

# Collect base-window results for all 4 markets
base_results = [r for r in results_rows if "Base" in r["window"]]

# Criterion 1: SPY TOM mean > 0 with p < 0.10
spy_base = [r for r in base_results if r["ticker"] == "SPY"][0]
c1_pass = spy_base["p_value"] < 0.10 and spy_base["tom_ann_ret"] > 0
c1_label = f"SPY TOM t-test p={spy_base['p_value']:.4f} < 0.10 and mean > 0"

# Criterion 2: At least 3 of 4 markets have TOM mean > 0
n_positive_markets = sum(1 for r in base_results if r["tom_ann_ret"] > 0)
c2_pass = n_positive_markets >= 3
c2_label = f"{n_positive_markets}/4 markets have TOM mean > 0"

# Criterion 3: SPY TOM Sharpe > SPY buy-hold Sharpe
c3_pass = spy_base["tom_sharpe"] > spy_base["bh_sharpe"]
c3_label = f"SPY TOM Sharpe ({spy_base['tom_sharpe']:+.3f}) > BH Sharpe ({spy_base['bh_sharpe']:+.3f})"

# Criterion 4: 2014-2024 sub-period SPY TOM mean > 0
recent = [r for r in sub_results if r["period"] == "2014-2024"][0]
c4_pass = recent["tom_ann"] > 0
c4_label = f"2014-2024 SPY TOM ann return = {recent['tom_ann']:+.4f} > 0"

criteria = [
    ("C1", c1_label, c1_pass),
    ("C2", c2_label, c2_pass),
    ("C3", c3_label, c3_pass),
    ("C4", c4_label, c4_pass),
]

print()
all_pass = True
for cid, label, passed in criteria:
    mark = "✓" if passed else "✗"
    print(f"  {mark} {cid}: {label}")
    if not passed:
        all_pass = False

print()
if all_pass:
    print("  ═══════════════════════════════════")
    print("  ║        VERDICT:  GO              ║")
    print("  ║  Proceed to Phase 2 (backtest)   ║")
    print("  ═══════════════════════════════════")
else:
    print("  ═══════════════════════════════════")
    print("  ║      VERDICT:  NO-GO             ║")
    print("  ║  Do NOT proceed to Phase 2       ║")
    print("  ═══════════════════════════════════")

print("\nDone.")
