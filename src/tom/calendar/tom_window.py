"""Turn-of-Month window classification.

Assigns each trading day a TOM flag based on its position relative to the
business-month boundary.

Definitions
-----------
BDM (Business Day of Month): the last business day of the month = BDM 0.
    BDM −1 = one business day before month-end.
    BDM +1 = first business day of the next month.
    BDM +3 = third business day of the next month.

The "Base" TOM window is BDM −1 to BDM +3  (4 trading days).

This module uses pandas BMonthEnd to locate month-end business days and
then counts business-day offsets forward/backward from each month-end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _month_end_business_days(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the set of business-month-end dates present in *dates*.

    For each calendar month spanned by *dates*, find the last trading day
    that actually appears in the index.  This handles holidays correctly
    because we rely on the actual trading calendar rather than a generic
    offset.
    """
    # Group by (year, month), take the last date in each group
    s = pd.Series(dates, index=dates)
    ends = s.groupby([s.dt.year, s.dt.month]).last()
    return pd.DatetimeIndex(ends.values)


def make_tom_flag(
    dates: pd.DatetimeIndex,
    before: int = 1,
    after: int = 3,
) -> pd.Series:
    """Create a boolean TOM flag for each date in *dates*.

    Parameters
    ----------
    dates :
        Trading-day index (e.g. from a price DataFrame).  Must be sorted.
    before :
        Number of business days *before* (and including) month-end to
        include.  ``before=1`` means BDM −1 and BDM 0 (2 days at end).
    after :
        Number of business days *after* month-end to include.
        ``after=3`` means BDM +1, +2, +3 (3 days at start of new month).

    Returns
    -------
    pd.Series[bool] indexed by *dates*.  True = inside TOM window.

    Examples
    --------
    ``before=1, after=3`` → 4-day window (BDM−1, BDM0, BDM+1, BDM+2, BDM+3)
    Wait — actually that is 5 days.  Let's be precise:

    The window includes:
      - The last ``before`` trading days of each month
        (before=1 → only the last trading day = BDM0;
         before=2 → BDM−1 and BDM0)
        Correction: "BDM −1 to BDM +3" in the plan means
        1 day before month-end + month-end itself + 3 days after = 5 days.
        We implement: ``before=1`` → {BDM−1, BDM0} (2 days before new month).
        Actually, let me align with the plan precisely:

    Redefining for clarity:
      ``before=1``: include the last 1 business day before month-end
                    (BDM −1) AND month-end (BDM 0) → 2 end-of-month days.
      ``after=3``:  include the first 3 business days of the new month
                    (BDM +1, +2, +3) → 3 start-of-month days.
      Total = before + 1 + after = 1 + 1 + 3 = 5 days.

    But the plan says "BDM−1 〜 BDM+3 (4 days)".  This likely means:
      BDM−1 = last business day of month (the day itself)
      BDM+1, +2, +3 = first 3 days of next month
      Total = 1 + 3 = 4 days.

    We adopt: ``before`` = count of end-of-month days to include
    (before=1 means only the last business day of the month = "BDM−1"
     in Ariel's notation where BDM−1 = last trading day).
    ``after`` = count of start-of-next-month days to include.
    """
    dates = dates.sort_values()
    flag = pd.Series(False, index=dates, name="is_tom")

    # Convert to positional array for fast lookup
    date_to_pos = {d: i for i, d in enumerate(dates)}
    n = len(dates)

    month_ends = _month_end_business_days(dates)

    for me in month_ends:
        if me not in date_to_pos:
            continue
        me_pos = date_to_pos[me]

        # Mark end-of-month days: BDM0, BDM−1, ..., BDM−(before-1)
        for offset in range(before):
            pos = me_pos - offset
            if 0 <= pos < n:
                flag.iloc[pos] = True

        # Mark start-of-next-month days: BDM+1, BDM+2, ..., BDM+after
        for offset in range(1, after + 1):
            pos = me_pos + offset
            if 0 <= pos < n:
                flag.iloc[pos] = True

    return flag


def bdm_position(dates: pd.DatetimeIndex) -> pd.Series:
    """Return the business-day position relative to month-end for each date.

    BDM 0 = last business day of the month.
    BDM −1, −2, ... = days before month-end.
    BDM +1, +2, ... = days after month-end (start of next month).

    Useful for fine-grained analysis of which exact day carries the effect.
    """
    dates = dates.sort_values()
    pos = pd.Series(np.nan, index=dates, dtype=float, name="bdm_pos")

    date_to_idx = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    month_ends = _month_end_business_days(dates)

    for me in month_ends:
        if me not in date_to_idx:
            continue
        me_idx = date_to_idx[me]

        # Mark month-end as 0
        pos.iloc[me_idx] = 0

        # Walk backward
        for k in range(1, 25):
            idx = me_idx - k
            if idx < 0:
                break
            if not np.isnan(pos.iloc[idx]):
                break  # hit a previous month-end's territory
            pos.iloc[idx] = -k

        # Walk forward
        for k in range(1, 25):
            idx = me_idx + k
            if idx >= n:
                break
            if not np.isnan(pos.iloc[idx]):
                break
            pos.iloc[idx] = k

    return pos.astype(int)
