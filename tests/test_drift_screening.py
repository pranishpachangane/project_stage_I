from __future__ import annotations

import math

import numpy as np
import pytest

from driftcl.drift import (
    D030_BLOCK_LENGTH,
    D030_EFFECT_FLOOR,
    D030_LAST_TICK,
    D030_MAD_SCALE,
    D030_N_BLOCKS,
    D030_PELT_JUMP,
    D030_PELT_MIN_SIZE,
    D030_PELT_MODEL,
    D030_PENALTY_CONSTANT,
    D030_RECURRENCE_MULTIPLES,
    D030_RECURRENCE_PERIOD,
    D030_RECURRENCE_TOLERANCE,
    D030_STRONG_FLOOR,
    D030_STRONG_SIGMA_MULTIPLE,
    ChangeEvent,
    SeriesScreen,
    SigmaEstimate,
    block_signal,
    build_events,
    classify_event,
    detect_change_points,
    estimate_sigma,
    flag_recurrent,
    penalty,
    scaled_mad,
    screen_series,
    summarize_counts,
    validate_window,
)
from driftcl.drift.screening_calibration import (
    CALIBRATION_REPLICATES,
    CALIBRATION_ROWS,
    CALIBRATION_SEED,
    COACH_REFERENCE,
    D030_FIGURES,
    CalibrationRowResult,
    calibration_row,
    format_calibration_table,
)


def test_block_signal_matches_plain_loop_oracle_and_validates() -> None:
    rng = np.random.default_rng(12345)
    n_ticks = D030_BLOCK_LENGTH * D030_N_BLOCKS
    demand = rng.integers(0, 5000, size=n_ticks, dtype=np.int64)

    expected = np.empty(D030_N_BLOCKS, dtype=np.float64)
    for j in range(D030_N_BLOCKS):
        block_sum = 0
        start = j * D030_BLOCK_LENGTH
        for offset in range(D030_BLOCK_LENGTH):
            block_sum += int(demand[start + offset])
        expected[j] = math.log1p(block_sum)

    actual = block_signal(demand)
    assert actual.shape == (D030_N_BLOCKS,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="length"):
        block_signal(demand[:-1])
    with pytest.raises(ValueError, match="length"):
        block_signal(demand.reshape(D030_N_BLOCKS, D030_BLOCK_LENGTH))

    bad_neg = demand.copy()
    bad_neg[10] = -1
    with pytest.raises(ValueError, match="non-negative"):
        block_signal(bad_neg)

    bad_nan = demand.astype(np.float64)
    bad_nan[5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        block_signal(bad_nan)


def test_scaled_mad_and_estimate_sigma_hand_computed() -> None:
    # Hand-computed values: x = [1.0, 2.0, 4.0, 7.0, 11.0]
    # median(x) = 4.0, |x - 4| = [3, 2, 0, 3, 7], sorted = [0, 2, 3, 3, 7] -> mad = 3.0
    # sigma_marg = 1.4826 * 3.0 = 4.4478
    # diffs d = [1.0, 2.0, 3.0, 4.0], median(d) = 2.5
    # |d - 2.5| = [1.5, 0.5, 0.5, 1.5] -> mad = 1.0
    # sigma_diff = 1.4826 * 1.0 / sqrt(2)
    x = np.array([1.0, 2.0, 4.0, 7.0, 11.0], dtype=np.float64)
    expected_marg = 1.4826 * 3.0
    expected_diff = 1.4826 * 1.0 / math.sqrt(2.0)
    expected_hat = max(expected_diff, expected_marg)

    assert scaled_mad(x) == pytest.approx(expected_marg, rel=1e-12)
    sigma = estimate_sigma(x)
    assert isinstance(sigma, SigmaEstimate)
    assert sigma.sigma_diff == pytest.approx(expected_diff, rel=1e-12)
    assert sigma.sigma_marg == pytest.approx(expected_marg, rel=1e-12)
    assert sigma.sigma_hat == pytest.approx(expected_hat, rel=1e-12)

    # Case where sigma_diff > sigma_marg: alternating [0, 10, 0, 10, 0, 10]
    alt = np.array([0.0, 10.0, 0.0, 10.0, 0.0, 10.0], dtype=np.float64)
    sigma_alt = estimate_sigma(alt)
    # median(alt) = 5.0, |alt - 5| = all 5.0 -> mad = 5.0 -> sigma_marg = 1.4826 * 5
    # diffs = [10, -10, 10, -10, 10], median = 10 -> |d - 10| = [0, 20, 0, 20, 0] -> mad = 0
    assert sigma_alt.sigma_hat == pytest.approx(max(sigma_alt.sigma_diff, sigma_alt.sigma_marg))


def test_penalty_formula() -> None:
    sigma_hat = 0.75
    expected = 3.0 * (sigma_hat**2) * math.log(208)
    assert penalty(sigma_hat) == pytest.approx(expected, rel=1e-12)


def test_screen_series_constant_and_step_directions() -> None:
    constant = np.full(D030_N_BLOCKS, 3.5, dtype=np.float64)
    assert screen_series(constant) is None

    rng = np.random.default_rng(77)
    noise = rng.normal(0.0, 0.1, size=D030_N_BLOCKS)
    step_up = noise.copy()
    step_up[100:] += 2.0

    res_up = screen_series(step_up)
    assert res_up is not None
    qual_up = [ev for ev in res_up.events if ev.qualifying]
    assert len(qual_up) == 1
    assert abs(qual_up[0].block - 100) <= 2
    assert qual_up[0].direction == 1
    assert qual_up[0].strong is True
    assert qual_up[0].delta == pytest.approx(2.0, abs=0.15)

    step_down = (-noise).copy()
    step_down[100:] -= 2.0
    res_down = screen_series(step_down)
    assert res_down is not None
    qual_down = [ev for ev in res_down.events if ev.qualifying]
    assert len(qual_down) == 1
    assert abs(qual_down[0].block - 100) <= 2
    assert qual_down[0].direction == -1
    assert qual_down[0].strong is True
    assert qual_down[0].delta == pytest.approx(-2.0, abs=0.15)


def test_build_events_hand_delta_and_classify_boundaries() -> None:
    x = np.concatenate(
        [
            np.full(50, 1.0),
            np.full(60, 2.5),
            np.full(98, 2.0),
        ]
    )
    events = build_events(x, [50, 110], sigma_hat=0.4)
    assert len(events) == 2

    expected_delta_0 = float(np.mean(x[50:110]) - np.mean(x[0:50]))
    expected_delta_1 = float(np.mean(x[110:208]) - np.mean(x[50:110]))
    assert events[0].block == 50
    assert events[0].delta == pytest.approx(expected_delta_0, rel=1e-12)
    assert events[0].segment_end_block == 110
    assert events[1].block == 110
    assert events[1].delta == pytest.approx(expected_delta_1, rel=1e-12)
    assert events[1].segment_end_block == 208

    # Direct boundary tests on classify_event (not through Pelt)
    eps = 1e-12
    # Case 1: sigma_hat < 0.5 -> qualifying floor is 0.5, strong floor is 1.0
    assert classify_event(0.5, 0.2) == (1, True, False)
    assert classify_event(-0.5, 0.2) == (-1, True, False)
    assert classify_event(0.5 - eps, 0.2) == (1, False, False)
    assert classify_event(1.0, 0.2) == (1, True, True)
    assert classify_event(1.0 - eps, 0.2) == (1, True, False)

    # Case 2: sigma_hat > 0.5 -> qualifying floor is sigma_hat, strong floor is 2*sigma_hat
    sigma = 0.8
    assert classify_event(sigma, sigma) == (1, True, False)
    assert classify_event(sigma - eps, sigma) == (1, False, False)
    assert classify_event(-2.0 * sigma, sigma) == (-1, True, True)
    assert classify_event(-(2.0 * sigma - eps), sigma) == (-1, True, False)


def _oracle_flag_recurrent(events: list[ChangeEvent]) -> list[bool]:
    flags = [False] * len(events)
    for i, ei in enumerate(events):
        if not ei.qualifying:
            continue
        for j, ej in enumerate(events):
            if i == j or not ej.qualifying or ei.direction != ej.direction:
                continue
            if ei.block == ej.block:
                continue
            diff = abs(ej.block - ei.block)
            for k in (1, 2, 3):
                if abs(diff - 52 * k) <= 4:
                    flags[i] = True
                    flags[j] = True
    return flags


def test_flag_recurrent_boundaries_and_random_oracle() -> None:
    # Exact boundary cases for k in {1, 2, 3} with tolerance 4
    def _ev(block: int, direction: int = 1, qualifying: bool = True) -> ChangeEvent:
        return ChangeEvent(
            block=block,
            delta=1.0 * direction,
            direction=direction,
            qualifying=qualifying,
            strong=False,
            recurrent=False,
            segment_end_block=D030_N_BLOCKS,
        )

    for diff in (52 - 4, 52 + 4, 104, 156):
        out = flag_recurrent([_ev(10), _ev(10 + diff)])
        assert [e.recurrent for e in out] == [True, True]

    for diff in (52 - 5, 52 + 5, 208):
        out = flag_recurrent([_ev(0), _ev(diff)])
        assert [e.recurrent for e in out] == [False, False]

    # Opposite sign or non-qualifying must not trigger recurrence
    assert [e.recurrent for e in flag_recurrent([_ev(10, 1), _ev(62, -1)])] == [False, False]
    assert [e.recurrent for e in flag_recurrent([_ev(10, 1, qualifying=False), _ev(62, 1)])] == [
        False,
        False,
    ]

    # Non-transitivity: blocks 10, 66 (diff 56 -> match), 122 (122-66 = 56, 122-10 = 112).
    # When 66 is non-qualifying, 10 and 122 (diff 112) must NOT be flagged.
    non_trans = flag_recurrent(
        [
            _ev(10, qualifying=True),
            _ev(66, qualifying=False),
            _ev(122, qualifying=True),
        ]
    )
    assert [e.recurrent for e in non_trans] == [False, False, False]

    # Input objects remain unmutated even if recurrent=True was passed on a non-qualifying event
    stale = ChangeEvent(
        block=10, delta=0.1, direction=1, qualifying=False, strong=False, recurrent=True
    )
    cleared = flag_recurrent([stale])
    assert cleared[0].recurrent is False
    assert stale.recurrent is True

    # Brute-force oracle over 320 random event lists
    rng = np.random.default_rng(20261205)
    for _ in range(320):
        count = int(rng.integers(0, 12))
        blocks = rng.integers(0, D030_N_BLOCKS, size=count)
        dirs = rng.choice([-1, 1], size=count)
        quals = rng.choice([False, True], size=count)
        ev_list = [
            ChangeEvent(
                block=int(b),
                delta=float(d),
                direction=int(d),
                qualifying=bool(q),
                strong=bool(q),
            )
            for b, d, q in zip(blocks, dirs, quals, strict=True)
        ]
        actual = flag_recurrent(ev_list)
        expected = _oracle_flag_recurrent(ev_list)
        assert [e.recurrent for e in actual] == expected


def test_validate_window_and_summarize_counts() -> None:
    validate_window(261)
    with pytest.raises(ValueError, match="Invalid screened window"):
        validate_window(260)
    with pytest.raises(ValueError, match="Invalid screened window"):
        validate_window(-1)

    ev_q = ChangeEvent(
        block=20, delta=1.0, direction=1, qualifying=True, strong=False, recurrent=False
    )
    ev_qs = ChangeEvent(
        block=30, delta=2.0, direction=1, qualifying=True, strong=True, recurrent=False
    )
    ev_rec = ChangeEvent(
        block=80, delta=2.0, direction=1, qualifying=True, strong=True, recurrent=True
    )
    ev_nq = ChangeEvent(
        block=90, delta=0.1, direction=1, qualifying=False, strong=False, recurrent=False
    )
    scr = SeriesScreen(
        sigma=SigmaEstimate(0.2, 0.2, 0.2),
        penalty=1.0,
        change_points=(20, 30, 80, 90),
        events=(ev_q, ev_qs, ev_rec, ev_nq),
    )
    summary = summarize_counts([("core", scr), ("extended", None)])
    assert summary["all"].n_qual == 2
    assert summary["all"].n_strong == 1
    assert summary["core"].n_qual == 2
    assert summary["core"].n_strong == 1
    assert summary["extended"].n_qual == 0
    assert summary["sparse"].n_qual == 0


def test_calibration_constants_determinism_and_small_replicates() -> None:
    assert CALIBRATION_SEED == 20261205
    assert CALIBRATION_REPLICATES == 1000
    assert CALIBRATION_ROWS == (
        "iid_null",
        "ar1_0.5_null",
        "ar1_0.8_null",
        "sinusoid_null",
        "ar1_0.5_step_0.5",
        "ar1_0.5_step_1.0",
        "ar1_0.5_step_1.5",
    )

    r0_a = calibration_row(0, replicates=30)
    r0_b = calibration_row(0, replicates=30)
    assert r0_a == r0_b
    assert r0_a.share == 0.0

    r_ar08 = calibration_row(2, replicates=30)
    assert r_ar08.share >= 0.6

    r_step15 = calibration_row(6, replicates=30)
    assert r_step15.share >= 0.9


def test_d030_constants_pinned() -> None:
    assert D030_BLOCK_LENGTH == 5
    assert D030_N_BLOCKS == 208
    assert D030_LAST_TICK == 1300
    assert D030_PELT_MODEL == "l2"
    assert D030_PELT_MIN_SIZE == 8
    assert D030_PELT_JUMP == 2
    assert D030_PENALTY_CONSTANT == 3.0
    assert D030_MAD_SCALE == 1.4826
    assert D030_EFFECT_FLOOR == 0.5
    assert D030_STRONG_FLOOR == 1.0
    assert D030_STRONG_SIGMA_MULTIPLE == 2.0
    assert D030_RECURRENCE_PERIOD == 52
    assert D030_RECURRENCE_TOLERANCE == 4
    assert D030_RECURRENCE_MULTIPLES == (1, 2, 3)


def test_pelt_breakpoint_grid_and_minimum_segment() -> None:
    rng = np.random.default_rng(3)
    multi_cp_count = 0

    for _ in range(100):
        n_cuts = int(rng.integers(1, 5))
        cuts = sorted(int(c) for c in rng.choice(np.arange(10, 200), size=n_cuts, replace=False))
        x = rng.normal(0.0, 0.3, size=D030_N_BLOCKS)
        for cut in cuts:
            jump = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.5))
            x[cut:] += jump

        sigma_hat = estimate_sigma(x).sigma_hat
        bkps = detect_change_points(x, sigma_hat)
        for b in bkps:
            assert b % 2 == 0
        edges = [0, *bkps, D030_N_BLOCKS]
        for b1, b2 in zip(edges[:-1], edges[1:], strict=True):
            assert b2 - b1 >= 8
        if len(bkps) >= 2:
            multi_cp_count += 1

    assert multi_cp_count >= 30

    for seed in range(5):
        pulse_rng = np.random.default_rng(seed)
        x_pulse = pulse_rng.normal(0.0, 0.3, size=D030_N_BLOCKS)
        x_pulse[100:106] += 4.0
        sigma_hat = estimate_sigma(x_pulse).sigma_hat
        bkps = detect_change_points(x_pulse, sigma_hat)
        edges = [0, *bkps, D030_N_BLOCKS]
        assert min(b2 - b1 for b1, b2 in zip(edges[:-1], edges[1:], strict=True)) >= 8


def test_calibration_generators_match_d032_definitions() -> None:
    import driftcl.drift.screening_calibration as cal_mod

    def _draw_many(row_index: int, count: int) -> np.ndarray:
        rng = np.random.default_rng([1, row_index])
        return np.vstack([cal_mod._generate_row_series(row_index, rng) for _ in range(count)])

    # row 0: iid N(0, 0.5^2)
    arr0 = _draw_many(0, 400)
    assert float(np.std(arr0)) == pytest.approx(0.5, abs=0.02)

    # row 1: AR(1) phi=0.5
    arr1 = _draw_many(1, 400)
    assert float(np.std(arr1)) == pytest.approx(0.5 / math.sqrt(1.0 - 0.25), abs=0.04)
    lag1_r1 = [float(np.corrcoef(s[:-1], s[1:])[0, 1]) for s in arr1]
    assert float(np.mean(lag1_r1)) == pytest.approx(0.5, abs=0.05)

    # row 2: AR(1) phi=0.8
    arr2 = _draw_many(2, 400)
    assert float(np.std(arr2)) == pytest.approx(0.5 / math.sqrt(1.0 - 0.64), abs=0.06)
    lag1_r2 = [float(np.corrcoef(s[:-1], s[1:])[0, 1]) for s in arr2]
    assert float(np.mean(lag1_r2)) == pytest.approx(0.8, abs=0.05)

    # row 3: sinusoid amplitude 0.6, period 52, residual sd 0.5
    arr3 = _draw_many(3, 400)
    m3 = arr3.mean(axis=0)
    t_idx = np.arange(D030_N_BLOCKS, dtype=np.float64)
    amp = 2.0 * float(np.mean(m3 * np.sin(2.0 * math.pi * t_idx / 52.0)))
    assert amp == pytest.approx(0.6, abs=0.04)
    assert float(np.std(arr3 - m3)) == pytest.approx(0.5, abs=0.02)

    # rows 4, 5, 6: step 0.5, 1.0, 1.5 at block 100
    for row_idx, step_size in ((4, 0.5), (5, 1.0), (6, 1.5)):
        arr_step = _draw_many(row_idx, 600)
        m = arr_step.mean(axis=0)
        pre_mean = float(np.mean(m[:90]))
        elevated = [k for k in range(90, 115) if float(m[k]) - pre_mean > step_size / 2.0]
        assert elevated[0] == 100
        shift = float(np.mean(m[100:]) - np.mean(m[:100]))
        assert shift == pytest.approx(step_size, abs=0.12)


def test_calibration_detection_definitions_with_injected_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import driftcl.drift.screening_calibration as cal_mod

    def _inject(step_block: int, step_size: float) -> None:
        counter = {"n": 0}

        def _fake_gen(row_index: int, rng: np.random.Generator) -> np.ndarray:
            del row_index, rng
            local_rng = np.random.default_rng(500 + counter["n"])
            counter["n"] += 1
            x = local_rng.normal(0.0, 0.1, size=D030_N_BLOCKS)
            x[step_block:] += step_size
            return x

        monkeypatch.setattr(cal_mod, "_generate_row_series", _fake_gen)

    # Null row (index 1): small step (+0.3) non-qualifying -> 0.0; qualifying (+0.9) -> 1.0
    _inject(100, 0.3)
    assert calibration_row(1, replicates=3).share == 0.0
    _inject(100, 0.9)
    assert calibration_row(1, replicates=3).share == 1.0

    # Step row (index 4): distance and effect-size rules
    _inject(150, 0.9)
    assert calibration_row(4, replicates=3).share == 0.0
    _inject(100, 0.9)
    assert calibration_row(4, replicates=3).share == 1.0
    _inject(108, 0.9)
    assert calibration_row(4, replicates=3).share == 1.0
    _inject(110, 0.9)
    assert calibration_row(4, replicates=3).share == 0.0
    _inject(100, 0.3)
    assert calibration_row(4, replicates=3).share == 0.0


def test_calibration_reference_figures_pinned() -> None:
    assert CALIBRATION_ROWS == (
        "iid_null",
        "ar1_0.5_null",
        "ar1_0.8_null",
        "sinusoid_null",
        "ar1_0.5_step_0.5",
        "ar1_0.5_step_1.0",
        "ar1_0.5_step_1.5",
    )
    assert CALIBRATION_SEED == 20261205
    assert CALIBRATION_REPLICATES == 1000
    assert D030_FIGURES == (0, 14, 80, 17, 21, 90, 99)
    assert COACH_REFERENCE == (0, 18, 89, 18, 18, 91, 99)

    shares = (0.0, 0.123, 0.456, 0.789, 0.25, 0.5, 0.999)
    results = [
        CalibrationRowResult(name=name, share=share, replicates=100)
        for name, share in zip(CALIBRATION_ROWS, shares, strict=True)
    ]
    table_lines = format_calibration_table(results)
    assert len(table_lines) == 9
    for idx, (name, share, d030, coach) in enumerate(
        zip(CALIBRATION_ROWS, shares, D030_FIGURES, COACH_REFERENCE, strict=True)
    ):
        expected_line = f"| {name} | {100.0 * share:.1f} | {d030} | {coach} |"
        assert table_lines[idx + 2] == expected_line
