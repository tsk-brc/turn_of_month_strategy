"""Data fetcher for Turn-of-Month study.

Downloads OHLCV data via yfinance and caches to parquet.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).parents[3] / "data" / "raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Target universe
TICKERS: dict[str, str] = {
    "SPY":    "S&P 500",
    "QQQ":    "Nasdaq 100",
    "IWM":    "Russell 2000",
    "1306.T": "TOPIX ETF",
}


def fetch(
    ticker: str,
    start: str = "1993-01-01",
    end: str = "2024-12-31",
    refresh: bool = False,
) -> pd.DataFrame:
    """Download OHLCV for *ticker* and cache as parquet.

    Returns a DataFrame with columns: Open, High, Low, Close, Volume.
    Index is a DatetimeIndex named 'Date'.
    """
    safe = ticker.replace(".", "_")
    cache_path = CACHE_DIR / f"{safe}_{start[:4]}_{end[:4]}.parquet"

    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        return df

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {ticker}")

    # yfinance may return MultiIndex columns for single ticker
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.to_parquet(cache_path)
    return df


def fetch_all(
    start: str = "1993-01-01",
    end: str = "2024-12-31",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch all target tickers. Returns {ticker: DataFrame}."""
    result = {}
    for ticker in TICKERS:
        result[ticker] = fetch(ticker, start=start, end=end, refresh=refresh)
    return result
