from __future__ import annotations

import importlib.metadata

import pandas as pd
import pytest

from driftcl.config import load_config
from driftcl.drift import (
    D028_SUPPRESSION_BUDGET,
    D028_WINDOW_CANDIDATES,
    choose_window,
    expand_window,
    suppression_share,
    weekday_holiday_ticks,
)


def test_us_weekday_holiday_ticks() -> None:
    axis = pd.bdate_range("2012-01-02", "2016-12-30")
    us_ticks = weekday_holiday_ticks(["US"], axis)
    idx_by_date = {pd.Timestamp(ts): i for i, ts in enumerate(axis)}

    assert 0 in us_ticks  # 2012-01-02 observed New Year's Day
    assert idx_by_date[pd.Timestamp("2012-07-04")] in us_ticks
    assert idx_by_date[pd.Timestamp("2012-08-15")] not in us_ticks


def test_in_weekday_holiday_ticks() -> None:
    axis = pd.bdate_range("2012-01-02", "2016-12-30")
    in_ticks = weekday_holiday_ticks(["IN"], axis)
    idx_by_date = {pd.Timestamp(ts): i for i, ts in enumerate(axis)}

    assert idx_by_date[pd.Timestamp("2012-08-15")] in in_ticks
    assert idx_by_date[pd.Timestamp("2012-07-04")] not in in_ticks


def test_union_empty_and_unknown_country_codes() -> None:
    axis = pd.bdate_range("2012-01-02", "2016-12-30")
    us_ticks = weekday_holiday_ticks(["US"], axis)
    in_ticks = weekday_holiday_ticks(["IN"], axis)
    union_ticks = weekday_holiday_ticks(["IN", "US"], axis)

    assert union_ticks == (us_ticks | in_ticks)
    assert weekday_holiday_ticks([], axis) == frozenset()

    with pytest.raises(ValueError, match="XX"):
        weekday_holiday_ticks(["XX"], axis)


def test_weekend_holidays_are_dropped() -> None:
    axis = pd.bdate_range("2015-07-01", "2015-07-08")
    idx_by_date = {pd.Timestamp(ts): i for i, ts in enumerate(axis)}
    ticks = weekday_holiday_ticks(["US"], axis)
    # 2015-07-04 is a Saturday and is not on the axis; the observed date is Friday 07-03.
    assert ticks == frozenset({idx_by_date[pd.Timestamp("2015-07-03")]})
    assert idx_by_date[pd.Timestamp("2015-07-06")] not in ticks


def test_invalid_axis_raises_value_error() -> None:
    decreasing = pd.DatetimeIndex(["2012-01-03", "2012-01-02"])
    duplicated = pd.DatetimeIndex(["2012-01-02", "2012-01-02", "2012-01-03"])

    with pytest.raises(ValueError, match="axis"):
        weekday_holiday_ticks(["US"], decreasing)
    with pytest.raises(ValueError, match="axis"):
        weekday_holiday_ticks(["US"], duplicated)
    with pytest.raises(ValueError, match="axis"):
        weekday_holiday_ticks([], decreasing)


def _oracle_expand_window(ticks: list[int], window: int, n_ticks: int) -> frozenset[int]:
    result: set[int] = set()
    for tick in ticks:
        for offset in range(-window, window + 1):
            candidate = tick + offset
            if 0 <= candidate < n_ticks:
                result.add(candidate)
    return frozenset(result)


def test_expand_window_matches_oracle_and_validates() -> None:
    cases: list[tuple[list[int], int, int]] = [
        ([], 0, 10),
        ([0, 4, 9], 0, 10),
        ([0, 9], 2, 10),
        ([2, 3, 4], 2, 8),
        ([0, 5], 3, 6),
    ]
    for ticks, window, n_ticks in cases:
        assert expand_window(ticks, window, n_ticks) == _oracle_expand_window(
            ticks, window, n_ticks
        )

    assert expand_window([1, 5, 8], 0, 10) == frozenset({1, 5, 8})

    with pytest.raises(ValueError, match="window"):
        expand_window([1], -1, 10)
    with pytest.raises(ValueError, match="n_ticks"):
        expand_window([], 0, 0)
    with pytest.raises(ValueError, match="outside valid range"):
        expand_window([10], 1, 10)
    with pytest.raises(ValueError, match="outside valid range"):
        expand_window([-1], 0, 10)


def test_suppression_share_inclusive_and_validation() -> None:
    # Range 10..14 has 5 ticks: {10, 11, 12, 13, 14}. Ticks 9 and 15 are outside and ignored.
    suppressed = [9, 10, 10, 14, 15]
    assert suppression_share(suppressed, 10, 14) == pytest.approx(2 / 5)
    assert suppression_share([], 0, 0) == pytest.approx(0.0)
    assert suppression_share([0], 0, 0) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Invalid tick range"):
        suppression_share([0], -1, 5)
    with pytest.raises(ValueError, match="Invalid tick range"):
        suppression_share([0], 6, 5)


def test_choose_window_synthetic_cases() -> None:
    # (a) 100 warmup ticks (0..99), holidays at 10, 50, 90:
    # w=0 -> 3/100, w=1 -> 9/100 (<= 0.10), w=2 -> 15/100 (> 0.10).
    # The largest eligible window is 1.
    assert choose_window([10, 50, 90], n_ticks=200, warmup_last_tick=99) == 1

    # (b) Exact 0.10 boundary on 100 warmup ticks (0..99):
    # 2 holidays with w=2 suppress 2*5 = 10 ticks (10/100 = 0.10 -> eligible).
    assert choose_window([20, 60], n_ticks=200, warmup_last_tick=99, candidates=(0, 1, 2)) == 2
    # Exact 10-vs-11 boundary at w=0: 10 ticks -> 0.10 (eligible), 11 ticks -> rejected.
    ten_ticks = list(range(0, 50, 5))
    assert choose_window(ten_ticks, n_ticks=200, warmup_last_tick=99, candidates=(0, 1)) == 0
    eleven_ticks = [*ten_ticks, 99]
    with pytest.raises(ValueError, match="D-028"):
        choose_window(eleven_ticks, n_ticks=200, warmup_last_tick=99, candidates=(0, 1))

    # (c) No eligible candidate raises ValueError mentioning D-028.
    with pytest.raises(ValueError, match="D-028"):
        choose_window(list(range(20)), n_ticks=100, warmup_last_tick=99)

    # (d) Empty candidates raises ValueError.
    with pytest.raises(ValueError, match="candidates"):
        choose_window([10], n_ticks=100, warmup_last_tick=99, candidates=())

    # (e) Holidays far after the warm-up (150, 180) do not change the result.
    base = [10, 30, 50]
    assert choose_window(base, n_ticks=200, warmup_last_tick=99) == 1
    assert choose_window([*base, 150, 180], n_ticks=200, warmup_last_tick=99) == 1

    # Lead window: base holidays 10, 30, 50 give w=1 -> 9/100 = 0.09, eligible at budget 0.09.
    # Adding a holiday at tick 100 (= warmup_last_tick + 1) puts tick 99 into its w=1 window,
    # so w=1 -> 10/100 = 0.10 > 0.09 and the chosen window drops to 0.
    # This pins that holidays just after the warm-up still count through their lead window.
    assert choose_window(base, n_ticks=200, warmup_last_tick=99, budget=0.09) == 1
    assert choose_window([*base, 100], n_ticks=200, warmup_last_tick=99, budget=0.09) == 0


def test_locked_holidays_version_and_d028_real_axis_counts() -> None:
    installed_version = importlib.metadata.version("holidays")
    assert installed_version == "0.108", (
        f"Installed holidays version {installed_version!r} != '0.108'; "
        "a different holidays version changes D-028 counts and needs a new decision (D-028 6)"
    )

    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    warmup_last_tick = cfg.evaluation.eval_start_tick - 1

    us_ticks = weekday_holiday_ticks(["US"], axis)
    in_ticks = weekday_holiday_ticks(["IN"], axis)
    union_ticks = weekday_holiday_ticks(["IN", "US"], axis)

    assert len(axis) == 1305
    assert len(us_ticks) == 50
    assert len(in_ticks) == 68
    assert len(union_ticks) == 112

    expected_warmup_counts = {0: 21, 1: 59, 2: 91, 3: 119}
    for window, expected_count in expected_warmup_counts.items():
        suppressed = expand_window(union_ticks, window, len(axis))
        warmup_count = sum(1 for tick in suppressed if 0 <= tick <= warmup_last_tick)
        assert warmup_count == expected_count
        share = suppression_share(suppressed, 0, warmup_last_tick)
        assert share == pytest.approx(expected_count / (warmup_last_tick + 1))

    assert pytest.approx(0.10) == D028_SUPPRESSION_BUDGET
    assert D028_WINDOW_CANDIDATES == (0, 1, 2, 3)
    assert choose_window(union_ticks, len(axis), warmup_last_tick) == 0


def test_project_config_holiday_window_matches_choose_window() -> None:
    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    holiday_ticks = weekday_holiday_ticks(cfg.reference_model.country_calendars, axis)
    expected_window = choose_window(
        holiday_ticks,
        len(axis),
        cfg.evaluation.eval_start_tick - 1,
    )
    assert cfg.reference_model.holiday_window_days == expected_window
