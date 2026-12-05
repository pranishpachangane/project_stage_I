"""Holiday calendar and suppression-window helpers implementing D-028.

This module reads calendar dates only and never reads demand data.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import holidays
import pandas as pd

D028_SUPPRESSION_BUDGET: float = 0.10
D028_WINDOW_CANDIDATES: tuple[int, ...] = (0, 1, 2, 3)


def weekday_holiday_ticks(
    country_codes: Sequence[str],
    axis: pd.DatetimeIndex,
) -> frozenset[int]:
    """Return 0-based axis ticks that fall on public holidays for any listed country.

    Reads calendar dates only. Restricted to dates present in ``axis`` (so weekend
    holidays are dropped). Uses ``holidays.country_holidays`` defaults (national
    holidays only, no subdivision, observed dates included).
    """
    if axis.isna().any() or not axis.is_monotonic_increasing or not axis.is_unique:
        raise ValueError("axis must be strictly increasing, unique, and free of NaT")
    if not country_codes:
        return frozenset()

    years = sorted({int(year) for year in axis.year})
    timestamp_to_tick: dict[pd.Timestamp, int] = {
        cast(pd.Timestamp, pd.Timestamp(ts)): idx for idx, ts in enumerate(axis)
    }

    ticks: set[int] = set()
    for code in country_codes:
        try:
            calendar = holidays.country_holidays(code, years=years)
        except (NotImplementedError, KeyError, ValueError) as exc:
            raise ValueError(f"Unsupported holiday country code {code!r}: {exc}") from exc
        for holiday_date in calendar:
            tick = timestamp_to_tick.get(cast(pd.Timestamp, pd.Timestamp(holiday_date)))
            if tick is not None:
                ticks.add(tick)
    return frozenset(ticks)


def expand_window(
    ticks: Iterable[int],
    window: int,
    n_ticks: int,
) -> frozenset[int]:
    """Expand each tick ``t`` to ``t - window .. t + window``, clipped to ``0 .. n_ticks - 1``."""
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    if n_ticks < 1:
        raise ValueError(f"n_ticks must be >= 1, got {n_ticks}")

    expanded: set[int] = set()
    for tick in ticks:
        if tick < 0 or tick >= n_ticks:
            raise ValueError(f"tick {tick} is outside valid range 0..{n_ticks - 1}")
        start = max(0, tick - window)
        stop = min(n_ticks - 1, tick + window)
        expanded.update(range(start, stop + 1))
    return frozenset(expanded)


def suppression_share(
    suppressed: Iterable[int],
    first_tick: int,
    last_tick: int,
) -> float:
    """Return fraction of ticks in ``first_tick..last_tick`` (inclusive) in ``suppressed``."""
    if first_tick < 0 or first_tick > last_tick:
        raise ValueError(
            f"Invalid tick range [{first_tick}, {last_tick}]: require 0 <= first_tick <= last_tick"
        )
    in_range = {tick for tick in suppressed if first_tick <= tick <= last_tick}
    total = last_tick - first_tick + 1
    return len(in_range) / total


def choose_window(
    holiday_ticks: Iterable[int],
    n_ticks: int,
    warmup_last_tick: int,
    *,
    budget: float = D028_SUPPRESSION_BUDGET,
    candidates: Sequence[int] = D028_WINDOW_CANDIDATES,
) -> int:
    """Choose the largest candidate window whose warmup suppression share is at most ``budget``.

    Windows are expanded across all ``holiday_ticks`` on the full axis ``0 .. n_ticks - 1``,
    then counted over ``0 .. warmup_last_tick`` (inclusive). Implements the D-028 rule.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    base_ticks = frozenset(holiday_ticks)
    eligible: list[int] = []
    for window in candidates:
        suppressed = expand_window(base_ticks, window, n_ticks)
        share = suppression_share(suppressed, 0, warmup_last_tick)
        if share <= budget:
            eligible.append(window)

    if not eligible:
        raise ValueError(
            f"No candidate window in {tuple(candidates)} satisfies suppression budget {budget}; "
            "D-028 needs a new decision"
        )
    return max(eligible)
