"""Seeded synthetic calibration for the D-030 / D-032 screening procedure."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from driftcl.drift.screening import (
    D030_N_BLOCKS,
    D030_RECURRENCE_PERIOD,
    build_events,
    detect_change_points,
    estimate_sigma,
)

CALIBRATION_SEED: int = 20261205
CALIBRATION_REPLICATES: int = 1000
CALIBRATION_NOISE_SD: float = 0.5
CALIBRATION_STEP_BLOCK: int = 100
CALIBRATION_STEP_TOLERANCE: int = 8
CALIBRATION_SINUSOID_AMPLITUDE: float = 0.6

CALIBRATION_ROWS: tuple[str, ...] = (
    "iid_null",
    "ar1_0.5_null",
    "ar1_0.8_null",
    "sinusoid_null",
    "ar1_0.5_step_0.5",
    "ar1_0.5_step_1.0",
    "ar1_0.5_step_1.5",
)
D030_FIGURES: tuple[int, ...] = (0, 14, 80, 17, 21, 90, 99)
COACH_REFERENCE: tuple[int, ...] = (0, 18, 89, 18, 18, 91, 99)


@dataclass(frozen=True)
class CalibrationRowResult:
    """Detection rate for one synthetic calibration row (D-032 10)."""

    name: str
    share: float
    replicates: int


def _simulate_ar1(
    rng: np.random.Generator,
    phi: float,
    n_blocks: int,
    noise_sd: float,
) -> NDArray[np.float64]:
    x = np.empty(n_blocks, dtype=np.float64)
    x[0] = rng.normal(0.0, noise_sd / math.sqrt(1.0 - phi * phi))
    innovations = rng.normal(0.0, noise_sd, size=n_blocks - 1)
    for t in range(1, n_blocks):
        x[t] = phi * x[t - 1] + innovations[t - 1]
    return x


def _generate_row_series(row_index: int, rng: np.random.Generator) -> NDArray[np.float64]:
    n = D030_N_BLOCKS
    sd = CALIBRATION_NOISE_SD
    if row_index == 0:
        return rng.normal(0.0, sd, size=n)
    if row_index == 1:
        return _simulate_ar1(rng, 0.5, n, sd)
    if row_index == 2:
        return _simulate_ar1(rng, 0.8, n, sd)
    if row_index == 3:
        t = np.arange(n, dtype=np.float64)
        seasonal = CALIBRATION_SINUSOID_AMPLITUDE * np.sin(
            2.0 * math.pi * t / D030_RECURRENCE_PERIOD
        )
        return seasonal + rng.normal(0.0, sd, size=n)

    step_sizes = {4: 0.5, 5: 1.0, 6: 1.5}
    if row_index in step_sizes:
        x = _simulate_ar1(rng, 0.5, n, sd)
        x[CALIBRATION_STEP_BLOCK:] += step_sizes[row_index]
        return x
    raise ValueError(f"row_index must be in 0..{len(CALIBRATION_ROWS) - 1}, got {row_index}")


def calibration_row(
    row_index: int,
    replicates: int = CALIBRATION_REPLICATES,
) -> CalibrationRowResult:
    """Run one synthetic calibration row using ``default_rng([CALIBRATION_SEED, row_index])``."""
    if not (0 <= row_index < len(CALIBRATION_ROWS)):
        raise ValueError(f"row_index must be in 0..{len(CALIBRATION_ROWS) - 1}, got {row_index}")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")

    rng = np.random.default_rng([CALIBRATION_SEED, row_index])
    is_step_row = row_index >= 4
    hits = 0

    for _ in range(replicates):
        x = _generate_row_series(row_index, rng)
        sigma = estimate_sigma(x)
        if sigma.sigma_hat == 0.0:
            continue
        bkps = detect_change_points(x, sigma.sigma_hat)
        # Recurrence guard is not applied in any calibration row (D-032 10).
        events = build_events(x, bkps, sigma.sigma_hat)
        if is_step_row:
            detected = any(
                ev.qualifying
                and abs(ev.block - CALIBRATION_STEP_BLOCK) <= CALIBRATION_STEP_TOLERANCE
                for ev in events
            )
        else:
            detected = any(ev.qualifying for ev in events)
        if detected:
            hits += 1

    return CalibrationRowResult(
        name=CALIBRATION_ROWS[row_index],
        share=hits / replicates,
        replicates=replicates,
    )


def run_calibration(
    replicates: int = CALIBRATION_REPLICATES,
) -> tuple[CalibrationRowResult, ...]:
    """Run all seven synthetic calibration rows in D-032 10 order."""
    return tuple(
        calibration_row(row_index, replicates=replicates)
        for row_index in range(len(CALIBRATION_ROWS))
    )


def format_calibration_table(results: Sequence[CalibrationRowResult]) -> list[str]:
    """Format calibration results as an ASCII Markdown table beside D-030 and coach references."""
    if len(results) != len(CALIBRATION_ROWS):
        raise ValueError(f"Expected {len(CALIBRATION_ROWS)} calibration rows, got {len(results)}")
    lines = [
        "| Row | Measured (%) | D-030 (%) | Coach Reference (%) |",
        "|---|---|---|---|",
    ]
    for res, d030_pct, coach_pct in zip(results, D030_FIGURES, COACH_REFERENCE, strict=True):
        measured_pct = 100.0 * res.share
        lines.append(f"| {res.name} | {measured_pct:.1f} | {d030_pct} | {coach_pct} |")
    return lines
