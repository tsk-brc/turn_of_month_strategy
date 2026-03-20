"""Step 1: Download data and print basic statistics.

Usage
-----
    python scripts/01_data_and_stats.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd

from tom.data.fetcher import TICKERS, fetch_all
from tom.evaluation.metrics import annualized_return, max_drawdown, sharpe_ratio

print("=" * 60)
print("Turn-of-Month Effect — Step 1: Data & Basic Statistics")
print("=" * 60)

data = fetch_all(start="1993-01-01", end="2024-12-31")

print("\n  [Dataset summary]\n")
for ticker, label in TICKERS.items():
    df = data[ticker]
    cc = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    print(f"  {ticker:8} ({label:15})  "
          f"{cc.index[0]:%Y-%m-%d} → {cc.index[-1]:%Y-%m-%d}  "
          f"n={len(cc):5d}  "
          f"ann_ret={annualized_return(cc):+.4f}  "
          f"Sharpe={sharpe_ratio(cc):+.3f}  "
          f"maxDD={max_drawdown(cc):+.3f}")

print("\nData cached to data/raw/")
print("Done.")
