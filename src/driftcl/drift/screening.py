"""Natural-drift screening library implementing D-030 and D-032.

Pure statistical functions with no IO, no randomness, and no global state.
Reads demand values only; demand_net never enters any calculation here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import ruptures  # type: ignore[import-untyped]
from numpy.typing import NDArray

D030_BLOCK_LENGTH: int = 5  # D-030 3: consecutive business ticks per block
D030_N_BLOCKS: int = 208  # D-030 3: number of consecutive screened blocks
D030_LAST_TICK: int = 1300  # D-030 3: final screened tick (inclusive)
D030_PELT_MODEL: str = "l2"  # D-030 4: ruptures Pelt cost model
D030_PELT_MIN_SIZE: int = 8  # D-030 4: minimum segment size in blocks
D030_PELT_JUMP: int = 2  # D-030 4: Pelt candidate grid step in blocks
D030_PENALTY_CONSTANT: float = 3.0  # D-030 4: penalty multiplier in c * sigma_hat^2 * ln(N)
D030_MAD_SCALE: float = 1.4826  # D-030 4: normal-consistent MAD scale factor
D030_EFFECT_FLOOR: float = 0.5  # D-030 5: minimum |delta| for a qualifying event
D030_STRONG_FLOOR: float = 1.0  # D-030 5: minimum |delta| for a strong event
D030_STRONG_SIGMA_MULTIPLE: float = 2.0  # D-030 5: sigma_hat multiple for a strong event
D030_RECURRENCE_PERIOD: int = 52  # D-030 6: seasonal period in blocks
D030_RECURRENCE_TOLERANCE: int = 4  # D-030 6: recurrence matching tolerance in blocks
D030_RECURRENCE_MULTIPLES: tuple[int, ...] = (1, 2, 3)  # D-030 6: yearly multiples


@dataclass(frozen=True)
class SigmaEstimate:
    """Robust scale estimates for a block log-demand series (D-030 4, D-032 4)."""

    sigma_diff: float
    sigma_marg: float
    sigma_hat: float


@dataclass(frozen=True)
class ChangeEvent:
    """Single Pelt change point with segment contrast and classification flags (D-032 6-7)."""

    block: int
    delta: float
    direction: int
    qualifying: bool
    strong: bool
    recurrent: bool = False
    segment_end_block: int = D030_N_BLOCKS


@dataclass(frozen=True)
class SeriesScreen:
    """Full screening output for one eligible, non-degenerate series (D-030, D-032)."""

    sigma: SigmaEstimate
    penalty: float
    change_points: tuple[int, ...]
    events: tuple[ChangeEvent, ...]


@dataclass(frozen=True)
class CountSummary:
    """Counts of non-recurrent qualifying and strong events (D-030 7, D-032 8)."""

    n_qual: int
    n_strong: int


def validate_window(first_tick: int) -> None:
    """Verify ``first_tick`` aligns with ``D030_N_BLOCKS`` and ``D030_LAST_TICK``."""
    expected_last = first_tick + D030_BLOCK_LENGTH * D030_N_BLOCKS - 1
    if first_tick < 0 or expected_last != D030_LAST_TICK:
        raise ValueError(
            f"Invalid screened window: first_tick={first_tick} gives last tick {expected_last}, "
            f"expected {D030_LAST_TICK}"
        )


def block_signal(daily_demand: Sequence[int] | NDArray[Any]) -> NDArray[np.float64]:
    """Compute ``ln(1 + block_sum)`` over consecutive blocks of ``D030_BLOCK_LENGTH`` ticks."""
    arr = np.asarray(daily_demand)
    expected_len = D030_BLOCK_LENGTH * D030_N_BLOCKS
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(f"daily_demand must be 1D of length {expected_len}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("daily_demand must contain only finite values")
    if bool((arr < 0).any()):
        raise ValueError("daily_demand must be non-negative")

    sum_dtype = np.int64 if np.issubdtype(arr.dtype, np.integer) else np.float64
    block_sums = arr.reshape(D030_N_BLOCKS, D030_BLOCK_LENGTH).sum(axis=1, dtype=sum_dtype)
    return np.log1p(block_sums.astype(np.float64))


def scaled_mad(a: Sequence[float] | NDArray[Any]) -> float:
    """Compute ``D030_MAD_SCALE * median(|a - median(a)|)`` for a non-empty 1D array."""
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"a must be non-empty 1D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("a must contain only finite values")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(D030_MAD_SCALE * mad)


def estimate_sigma(x: Sequence[float] | NDArray[Any]) -> SigmaEstimate:
    """Compute ``sigma_diff``, ``sigma_marg``, and ``sigma_hat`` per D-030 4 and D-032 4."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"x must be 1D with at least 2 elements, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("x must contain only finite values")

    diffs = np.diff(arr)
    sigma_diff = scaled_mad(diffs) / math.sqrt(2.0)
    sigma_marg = scaled_mad(arr)
    sigma_hat = max(sigma_diff, sigma_marg)
    return SigmaEstimate(sigma_diff=sigma_diff, sigma_marg=sigma_marg, sigma_hat=sigma_hat)


def penalty(sigma_hat: float, n_blocks: int = D030_N_BLOCKS) -> float:
    """Compute Pelt penalty ``D030_PENALTY_CONSTANT * sigma_hat**2 * ln(n_blocks)``."""
    if not math.isfinite(sigma_hat) or sigma_hat < 0.0:
        raise ValueError(f"sigma_hat must be finite and >= 0, got {sigma_hat}")
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2, got {n_blocks}")
    return float(D030_PENALTY_CONSTANT * (sigma_hat**2) * math.log(n_blocks))


def detect_change_points(
    x: Sequence[float] | NDArray[Any],
    sigma_hat: float,
) -> tuple[int, ...]:
    """Run ``ruptures.Pelt`` on ``x`` and return change-point block indices (excluding ``n``)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < D030_PELT_MIN_SIZE:
        raise ValueError(f"x must be 1D with length >= {D030_PELT_MIN_SIZE}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("x must contain only finite values")
    if not math.isfinite(sigma_hat) or sigma_hat <= 0.0:
        raise ValueError(f"sigma_hat must be finite and > 0 for Pelt, got {sigma_hat}")

    n_blocks = int(arr.size)
    pen = penalty(sigma_hat, n_blocks=n_blocks)
    algo = ruptures.Pelt(
        model=D030_PELT_MODEL,
        min_size=D030_PELT_MIN_SIZE,
        jump=D030_PELT_JUMP,
    ).fit(arr.reshape(-1, 1))
    raw_bkps = algo.predict(pen=pen)
    if not raw_bkps or int(raw_bkps[-1]) != n_blocks:
        raise RuntimeError(f"Unexpected ruptures output {raw_bkps!r} for n_blocks={n_blocks}")
    return tuple(int(b) for b in raw_bkps[:-1])


def classify_event(delta: float, sigma_hat: float) -> tuple[int, bool, bool]:
    """Classify a contrast ``delta`` into ``(direction, qualifying, strong)`` per D-030 5."""
    if not math.isfinite(delta):
        raise ValueError(f"delta must be finite, got {delta}")
    if not math.isfinite(sigma_hat) or sigma_hat < 0.0:
        raise ValueError(f"sigma_hat must be finite and >= 0, got {sigma_hat}")

    direction = 1 if delta >= 0.0 else -1
    abs_delta = abs(delta)
    qualifying = abs_delta >= max(D030_EFFECT_FLOOR, sigma_hat)
    strong = abs_delta >= max(D030_STRONG_FLOOR, D030_STRONG_SIGMA_MULTIPLE * sigma_hat)
    return direction, qualifying, strong


def build_events(
    x: Sequence[float] | NDArray[Any],
    change_points: Sequence[int],
    sigma_hat: float,
) -> tuple[ChangeEvent, ...]:
    """Construct ``ChangeEvent`` objects from ``x`` and Pelt ``change_points`` (D-032 6)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"x must be 1D with at least 2 elements, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("x must contain only finite values")

    n_blocks = int(arr.size)
    if not change_points:
        return ()

    prev = 0
    for b in change_points:
        if b <= prev or b >= n_blocks:
            raise ValueError(
                f"change_points must be strictly increasing within 1..{n_blocks - 1}, "
                f"got {tuple(change_points)}"
            )
        prev = b

    bounds = [0, *change_points, n_blocks]
    events: list[ChangeEvent] = []
    for idx, b in enumerate(change_points):
        seg_a = arr[bounds[idx] : b]
        seg_b = arr[b : bounds[idx + 2]]
        delta = float(np.mean(seg_b) - np.mean(seg_a))
        direction, qualifying, strong = classify_event(delta, sigma_hat)
        events.append(
            ChangeEvent(
                block=int(b),
                delta=delta,
                direction=direction,
                qualifying=qualifying,
                strong=strong,
                recurrent=False,
                segment_end_block=int(bounds[idx + 2]),
            )
        )
    return tuple(events)


def flag_recurrent(events: Sequence[ChangeEvent]) -> tuple[ChangeEvent, ...]:
    """Flag pairwise seasonal recurrence among same-sign qualifying events (D-030 6, D-032 7)."""
    n = len(events)
    flagged: set[int] = set()
    for i in range(n):
        ev_i = events[i]
        if not ev_i.qualifying:
            continue
        for j in range(i + 1, n):
            ev_j = events[j]
            if not ev_j.qualifying or ev_i.direction != ev_j.direction:
                continue
            if ev_i.block == ev_j.block:
                continue
            diff = abs(ev_j.block - ev_i.block)
            if any(
                abs(diff - D030_RECURRENCE_PERIOD * mult) <= D030_RECURRENCE_TOLERANCE
                for mult in D030_RECURRENCE_MULTIPLES
            ):
                flagged.add(i)
                flagged.add(j)

    return tuple(replace(ev, recurrent=(idx in flagged)) for idx, ev in enumerate(events))


def screen_series(x: Sequence[float] | NDArray[Any]) -> SeriesScreen | None:
    """Run D-030 / D-032 screening on one 208-block series; return ``None`` if degenerate."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size != D030_N_BLOCKS:
        raise ValueError(f"x must be 1D of length {D030_N_BLOCKS}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("x must contain only finite values")

    sigma = estimate_sigma(arr)
    if sigma.sigma_hat == 0.0:
        return None

    pen = penalty(sigma.sigma_hat, n_blocks=D030_N_BLOCKS)
    bkps = detect_change_points(arr, sigma.sigma_hat)
    raw_events = build_events(arr, bkps, sigma.sigma_hat)
    events = flag_recurrent(raw_events)
    return SeriesScreen(
        sigma=sigma,
        penalty=pen,
        change_points=bkps,
        events=events,
    )


def summarize_counts(
    screens_with_tiers: Iterable[tuple[str, SeriesScreen | None]],
    *,
    tiers: Sequence[str] = ("core", "extended", "sparse"),
) -> dict[str, CountSummary]:
    """Compute ``N_qual`` and ``N_strong`` overall (``all``) and per tier (D-032 8)."""
    qual_by_tier: dict[str, int] = {tier: 0 for tier in tiers}
    strong_by_tier: dict[str, int] = {tier: 0 for tier in tiers}
    total_qual = 0
    total_strong = 0

    for tier, screen in screens_with_tiers:
        if tier not in qual_by_tier:
            qual_by_tier[tier] = 0
            strong_by_tier[tier] = 0
        if screen is None:
            continue
        for ev in screen.events:
            if ev.qualifying and not ev.recurrent:
                qual_by_tier[tier] += 1
                total_qual += 1
                if ev.strong:
                    strong_by_tier[tier] += 1
                    total_strong += 1

    summary: dict[str, CountSummary] = {
        "all": CountSummary(n_qual=total_qual, n_strong=total_strong)
    }
    for tier in qual_by_tier:
        summary[tier] = CountSummary(
            n_qual=qual_by_tier[tier],
            n_strong=strong_by_tier[tier],
        )
    return summary
