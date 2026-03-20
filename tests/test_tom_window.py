"""Tests for tom.calendar.tom_window.

Tests use hand-verified trading calendars to ensure BDM computation
and TOM flag generation are correct.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tom.calendar.tom_window import (
    _month_end_business_days,
    bdm_position,
    make_tom_flag,
)


# ── Helper ────────────────────────────────────────────────────────────────────

def _bdays(start: str, end: str) -> pd.DatetimeIndex:
    """Generate US business-day index (no holiday removal)."""
    return pd.bdate_range(start, end)


# ── _month_end_business_days ─────────────────────────────────────────────────

class TestMonthEndBusinessDays:
    def test_jan_2024(self):
        dates = _bdays("2024-01-02", "2024-02-05")
        ends = _month_end_business_days(dates)
        assert pd.Timestamp("2024-01-31") in ends

    def test_feb_2024(self):
        dates = _bdays("2024-02-01", "2024-03-05")
        ends = _month_end_business_days(dates)
        assert pd.Timestamp("2024-02-29") in ends

    def test_multiple_months(self):
        dates = _bdays("2024-01-02", "2024-04-30")
        ends = _month_end_business_days(dates)
        assert pd.Timestamp("2024-01-31") in ends
        assert pd.Timestamp("2024-02-29") in ends
        assert pd.Timestamp("2024-03-29") in ends   # Fri 29th (31st is Sun)
        assert pd.Timestamp("2024-04-30") in ends

    def test_weekend_month_end(self):
        dates = _bdays("2024-03-01", "2024-03-31")
        ends = _month_end_business_days(dates)
        assert pd.Timestamp("2024-03-29") in ends
        assert pd.Timestamp("2024-03-31") not in ends


# ── make_tom_flag ─────────────────────────────────────────────────────────────

class TestMakeTomFlag:
    def test_base_window_jan_2024(self):
        """Base window: before=1, after=3 → BDM0 + BDM+1,+2,+3."""
        dates = _bdays("2024-01-02", "2024-02-15")
        flag = make_tom_flag(dates, before=1, after=3)

        # Jan 2024 month-end = 2024-01-31 (Wed)
        assert flag[pd.Timestamp("2024-01-31")] == True     # BDM0
        assert flag[pd.Timestamp("2024-02-01")] == True     # BDM+1
        assert flag[pd.Timestamp("2024-02-02")] == True     # BDM+2
        assert flag[pd.Timestamp("2024-02-05")] == True     # BDM+3 (Mon, skip weekend)
        assert flag[pd.Timestamp("2024-02-06")] == False    # BDM+4
        assert flag[pd.Timestamp("2024-01-30")] == False    # BDM−1

    def test_before2_after3(self):
        """before=2: include BDM−1 and BDM0."""
        dates = _bdays("2024-01-02", "2024-02-15")
        flag = make_tom_flag(dates, before=2, after=3)

        assert flag[pd.Timestamp("2024-01-30")] == True     # BDM−1
        assert flag[pd.Timestamp("2024-01-31")] == True     # BDM0
        assert flag[pd.Timestamp("2024-02-01")] == True     # BDM+1
        assert flag[pd.Timestamp("2024-01-29")] == False    # BDM−2

    def test_narrow_window(self):
        """before=1, after=2 → 3 days."""
        dates = _bdays("2024-01-02", "2024-02-15")
        flag = make_tom_flag(dates, before=1, after=2)

        assert flag[pd.Timestamp("2024-01-31")] == True
        assert flag[pd.Timestamp("2024-02-01")] == True
        assert flag[pd.Timestamp("2024-02-02")] == True
        assert flag[pd.Timestamp("2024-02-05")] == False

    def test_mid_month_days_are_false(self):
        """Days in the middle of a month should be False."""
        dates = _bdays("2024-01-02", "2024-03-29")
        flag = make_tom_flag(dates, before=1, after=3)

        assert flag[pd.Timestamp("2024-01-15")] == False
        assert flag[pd.Timestamp("2024-02-14")] == False
        assert flag[pd.Timestamp("2024-03-15")] == False

    def test_count_per_month(self):
        """Base window should produce about 4 TOM days per month."""
        dates = _bdays("2024-01-02", "2024-12-31")
        flag = make_tom_flag(dates, before=1, after=3)
        n_tom = flag.sum()
        assert 40 <= n_tom <= 56, f"Expected ~48 TOM days, got {n_tom}"

    def test_full_year_2023(self):
        """Verify specific month-ends in 2023 produce TOM flags."""
        dates = _bdays("2023-01-02", "2023-12-29")
        flag = make_tom_flag(dates, before=1, after=3)

        # June 2023: last bday = June 30 (Fri)
        assert flag[pd.Timestamp("2023-06-30")] == True
        assert flag[pd.Timestamp("2023-07-03")] == True     # Mon after
        # Sep 2023: last bday = Sep 29 (Fri)
        assert flag[pd.Timestamp("2023-09-29")] == True
        assert flag[pd.Timestamp("2023-10-02")] == True     # Mon


# ── bdm_position ──────────────────────────────────────────────────────────────

class TestBdmPosition:
    def test_month_end_is_zero(self):
        dates = _bdays("2024-01-02", "2024-02-15")
        pos = bdm_position(dates)
        assert pos[pd.Timestamp("2024-01-31")] == 0

    def test_positive_offsets(self):
        dates = _bdays("2024-01-02", "2024-02-15")
        pos = bdm_position(dates)
        assert pos[pd.Timestamp("2024-02-01")] == 1
        assert pos[pd.Timestamp("2024-02-02")] == 2
        assert pos[pd.Timestamp("2024-02-05")] == 3

    def test_negative_offsets(self):
        dates = _bdays("2024-01-02", "2024-02-15")
        pos = bdm_position(dates)
        assert pos[pd.Timestamp("2024-01-30")] == -1
        assert pos[pd.Timestamp("2024-01-29")] == -2

    def test_monotonic_within_month(self):
        dates = _bdays("2024-01-02", "2024-01-31")
        pos = bdm_position(dates)
        assert (pos <= 0).all()
        diffs = pos.diff().dropna()
        assert (diffs == 1).all()


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_single_month(self):
        dates = _bdays("2024-03-01", "2024-03-29")
        flag = make_tom_flag(dates, before=1, after=3)
        assert flag[pd.Timestamp("2024-03-29")] == True

    def test_empty_after(self):
        dates = _bdays("2024-01-02", "2024-02-15")
        flag = make_tom_flag(dates, before=1, after=0)
        assert flag[pd.Timestamp("2024-01-31")] == True
        assert flag[pd.Timestamp("2024-02-01")] == False

    def test_holiday_gap(self):
        """If a holiday is missing from the index, offsets skip it correctly."""
        dates = _bdays("2024-01-02", "2024-02-15")
        dates = dates.drop(pd.Timestamp("2024-02-01"))
        flag = make_tom_flag(dates, before=1, after=3)

        assert flag[pd.Timestamp("2024-01-31")] == True
        # Feb 1 is missing → positional offsets shift
        assert flag[pd.Timestamp("2024-02-02")] == True   # BDM+1
        assert flag[pd.Timestamp("2024-02-05")] == True   # BDM+2
        assert flag[pd.Timestamp("2024-02-06")] == True   # BDM+3
