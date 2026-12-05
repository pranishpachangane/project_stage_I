"""Execute the pre-registered D-030 / D-032 natural-drift screening protocol."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import ruptures  # type: ignore[import-untyped]
from numpy.typing import NDArray

from driftcl.analysis.report import EXPECTED_META_SHA256, EXPECTED_SERIES_SHA256
from driftcl.config import ProjectConfig, load_config
from driftcl.drift.screening import (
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
    CountSummary,
    SeriesScreen,
    block_signal,
    screen_series,
    summarize_counts,
    validate_window,
)
from driftcl.drift.screening_calibration import (
    CALIBRATION_REPLICATES,
    CALIBRATION_SEED,
    CalibrationRowResult,
    format_calibration_table,
    run_calibration,
)

SeriesKey = tuple[str, str]
CANONICAL_TIER_ORDER: tuple[str, ...] = ("core", "extended", "sparse")
D020_QUALIFYING_FLOOR: int = 5


class ScreeningStopError(Exception):
    """Raised when a pre-registered D-030 / D-032 stop condition fails."""


@dataclass(frozen=True)
class SeriesStatus:
    """Eligibility and screening metadata for one series."""

    key: SeriesKey
    tier: str
    first_record_tick: int
    first_record_date: str
    obs_before_first_screened: int
    status: str  # "eligible" | "introduction" | "insufficient_history"


@dataclass(frozen=True)
class CheckResult:
    """Provenance-free eligibility and return-day counts (--check-only output)."""

    total_series: int
    eligible_series: int
    introduction_series: int
    insufficient_history_series: int
    return_days_all: int
    return_days_eligible: int
    tier_reason_counts: dict[str, dict[str, int]]


@dataclass(frozen=True)
class _LoadedInputs:
    cfg: ProjectConfig
    axis: pd.DatetimeIndex
    first_tick: int
    series_sha256: str
    meta_sha256: str
    series_df: pd.DataFrame
    statuses: tuple[SeriesStatus, ...]
    check_result: CheckResult
    tier_order: tuple[str, ...]


@dataclass(frozen=True)
class ChangePointRow:
    """Single row of the report change-point table."""

    series_label: str
    tier: str
    block: int
    tick: int
    date_range: str
    direction: int
    delta: float
    sigma_hat: float
    qualifying: bool
    strong: bool
    recurrent: bool


@dataclass(frozen=True)
class DriftSegmentRow:
    """Single row of the report natural-drift segments table."""

    series_label: str
    tier: str
    start_tick: int
    end_tick: int
    length: int
    direction: int
    strong: bool


@dataclass(frozen=True)
class ScreeningOutcome:
    """Structured result returned by ``run_screening``."""

    check_result: CheckResult
    counts_by_tier: dict[str, CountSummary]
    change_points: tuple[ChangePointRow, ...]
    segments: tuple[DriftSegmentRow, ...]
    not_screened: tuple[SeriesStatus, ...]
    screened_no_cp: tuple[str, ...]
    calibration: tuple[CalibrationRowResult, ...]
    markdown: str


def _format_series_label(key: SeriesKey) -> str:
    return f"{key[0]} x {key[1]}"


def _compute_file_sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def _get_git_info(repo_dir: Path) -> tuple[str, bool]:
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        return sha_proc.stdout.strip(), len(status_proc.stdout.strip()) == 0
    except Exception:
        return "unknown", False


def _ordered_tiers(tiers: set[str]) -> tuple[str, ...]:
    ordered = [t for t in CANONICAL_TIER_ORDER if t in tiers]
    for extra in sorted(tiers):
        if extra not in ordered:
            ordered.append(extra)
    return tuple(ordered)


def _load_and_validate_inputs(
    *,
    config_path: Path,
    processed_dir: Path | None,
    expected_series_sha256: str,
    expected_meta_sha256: str,
) -> _LoadedInputs:
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config file: {config_path}")
    cfg = load_config(config_path)

    first_tick = cfg.evaluation.eval_start_tick
    validate_window(first_tick)

    data_dir = cfg.paths.processed_dir if processed_dir is None else processed_dir
    series_path = data_dir / "series.parquet"
    meta_path = data_dir / "series_meta.parquet"
    if not series_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Processed data files not found in {data_dir}")

    actual_series_sha = _compute_file_sha256_upper(series_path)
    actual_meta_sha = _compute_file_sha256_upper(meta_path)
    if actual_series_sha != expected_series_sha256.upper():
        raise ScreeningStopError(
            f"series.parquet SHA-256 mismatch: got {actual_series_sha}, "
            f"expected {expected_series_sha256.upper()}"
        )
    if actual_meta_sha != expected_meta_sha256.upper():
        raise ScreeningStopError(
            f"series_meta.parquet SHA-256 mismatch: got {actual_meta_sha}, "
            f"expected {expected_meta_sha256.upper()}"
        )

    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    if len(axis) <= D030_LAST_TICK:
        raise ScreeningStopError(
            f"Last screened tick {D030_LAST_TICK} is outside axis of length {len(axis)}"
        )
    date_to_tick: dict[pd.Timestamp, int] = {
        cast(pd.Timestamp, pd.Timestamp(ts)): idx for idx, ts in enumerate(axis)
    }

    series_df = pd.read_parquet(
        series_path,
        columns=["category", "warehouse", "date", "demand_net", "demand"],
    )
    meta_df = pd.read_parquet(
        meta_path,
        columns=["category", "warehouse", "tier", "first_date"],
    )

    if series_df.empty or meta_df.empty:
        raise ScreeningStopError("series.parquet and series_meta.parquet must be non-empty")

    if bool(meta_df[["category", "warehouse", "tier", "first_date"]].isna().to_numpy().any()):
        raise ScreeningStopError("series_meta.parquet contains null values in required columns")
    if bool(
        series_df[["category", "warehouse", "date", "demand_net", "demand"]].isna().to_numpy().any()
    ):
        raise ScreeningStopError("series.parquet contains null values in required columns")

    meta_keys: list[SeriesKey] = [
        (str(c), str(w)) for c, w in zip(meta_df["category"], meta_df["warehouse"], strict=True)
    ]
    if len(meta_keys) != len(set(meta_keys)):
        raise ScreeningStopError("Duplicate (category, warehouse) entries in series_meta.parquet")

    meta_tier: dict[SeriesKey, str] = {}
    meta_first_tick: dict[SeriesKey, int] = {}
    for c, w, tier, f_date in zip(
        meta_df["category"],
        meta_df["warehouse"],
        meta_df["tier"],
        meta_df["first_date"],
        strict=True,
    ):
        key = (str(c), str(w))
        ts = cast(pd.Timestamp, pd.Timestamp(f_date))
        tick_val = date_to_tick.get(ts)
        if tick_val is None:
            raise ScreeningStopError(
                f"series_meta.parquet first_date {ts.isoformat()} for {key} is not on axis"
            )
        meta_tier[key] = str(tier)
        meta_first_tick[key] = tick_val

    series_dates = pd.to_datetime(series_df["date"])
    mapped_ticks = series_dates.map(date_to_tick)
    if mapped_ticks.isna().any():
        bad_idx = int(mapped_ticks.isna().to_numpy().nonzero()[0][0])
        bad_date = pd.Timestamp(series_dates.iloc[bad_idx])
        raise ScreeningStopError(f"series.parquet date {bad_date.isoformat()} is not on axis")

    series_df = series_df.copy()
    series_df["tick"] = mapped_ticks.astype(np.int64)

    series_key_pairs = list(
        zip(
            series_df["category"].astype(str),
            series_df["warehouse"].astype(str),
            strict=True,
        )
    )
    series_set = set(series_key_pairs)
    meta_set = set(meta_keys)
    if series_set != meta_set:
        only_series = sorted(series_set - meta_set)
        only_meta = sorted(meta_set - series_set)
        raise ScreeningStopError(
            f"Series set mismatch between series.parquet and series_meta.parquet: "
            f"only_in_series={only_series[:5]}, only_in_meta={only_meta[:5]}"
        )

    if series_df.duplicated(subset=["category", "warehouse", "tick"]).any():
        raise ScreeningStopError("Duplicate (category, warehouse, tick) rows in series.parquet")

    min_tick_map: dict[SeriesKey, int] = {}
    for key_pair, tick_raw in zip(
        series_key_pairs, series_df["tick"].to_numpy(dtype=np.int64), strict=True
    ):
        t_val = int(tick_raw)
        prev = min_tick_map.get(key_pair)
        if prev is None or t_val < prev:
            min_tick_map[key_pair] = t_val

    all_keys = sorted(meta_set)
    tier_order = _ordered_tiers(set(meta_tier.values()))
    statuses: list[SeriesStatus] = []
    reason_keys = ("eligible", "introduction", "insufficient_history")
    tier_reason_counts: dict[str, dict[str, int]] = {
        tier: {r: 0 for r in reason_keys} for tier in tier_order
    }
    eligible_keys: set[SeriesKey] = set()

    for key in all_keys:
        actual_first_tick = min_tick_map[key]
        expected_first_tick = meta_first_tick[key]
        if actual_first_tick != expected_first_tick:
            raise ScreeningStopError(
                f"First record tick mismatch for {_format_series_label(key)}: "
                f"series.parquet has {actual_first_tick}, "
                f"series_meta.parquet has {expected_first_tick}"
            )
        obs_before = max(0, first_tick - actual_first_tick)
        if actual_first_tick >= first_tick:
            status_name = "introduction"
        elif obs_before < cfg.evaluation.min_history_days:
            status_name = "insufficient_history"
        else:
            status_name = "eligible"
            eligible_keys.add(key)

        tier = meta_tier[key]
        tier_reason_counts[tier][status_name] += 1
        first_date_str = cast(pd.Timestamp, axis[actual_first_tick]).strftime("%Y-%m-%d")
        statuses.append(
            SeriesStatus(
                key=key,
                tier=tier,
                first_record_tick=actual_first_tick,
                first_record_date=first_date_str,
                obs_before_first_screened=obs_before,
                status=status_name,
            )
        )

    in_window = (series_df["tick"] >= first_tick) & (series_df["tick"] <= D030_LAST_TICK)
    is_return = series_df["demand_net"] < 0
    return_all = int((in_window & is_return).to_numpy().sum())

    if eligible_keys:
        eligible_mask = pd.Series(
            [pair in eligible_keys for pair in series_key_pairs],
            index=series_df.index,
            dtype=bool,
        )
        return_eligible = int((in_window & is_return & eligible_mask).to_numpy().sum())
    else:
        return_eligible = 0

    check_result = CheckResult(
        total_series=len(statuses),
        eligible_series=sum(1 for s in statuses if s.status == "eligible"),
        introduction_series=sum(1 for s in statuses if s.status == "introduction"),
        insufficient_history_series=sum(1 for s in statuses if s.status == "insufficient_history"),
        return_days_all=return_all,
        return_days_eligible=return_eligible,
        tier_reason_counts=tier_reason_counts,
    )

    demand_df = cast(pd.DataFrame, series_df[["category", "warehouse", "tick", "demand"]].copy())
    return _LoadedInputs(
        cfg=cfg,
        axis=axis,
        first_tick=first_tick,
        series_sha256=actual_series_sha,
        meta_sha256=actual_meta_sha,
        series_df=demand_df,
        statuses=tuple(statuses),
        check_result=check_result,
        tier_order=tier_order,
    )


def format_check_summary(result: CheckResult) -> str:
    """Format provenance-free eligibility and return-day counts without leakage."""
    lines = [
        f"total_series: {result.total_series}",
        f"eligible: {result.eligible_series}",
        f"introduction: {result.introduction_series}",
        f"insufficient_history: {result.insufficient_history_series}",
        f"return_days_all: {result.return_days_all}",
        f"return_days_eligible: {result.return_days_eligible}",
        "per_tier:",
    ]
    for tier, counts in result.tier_reason_counts.items():
        lines.append(
            f"  {tier}: eligible={counts['eligible']}, "
            f"introduction={counts['introduction']}, "
            f"insufficient_history={counts['insufficient_history']}"
        )
    return "\n".join(lines)


def run_check(
    *,
    config_path: Path = Path("configs/project.yaml"),
    processed_dir: Path | None = None,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
) -> CheckResult:
    """Run hash, axis, eligibility, and return-day checks without any segmentation."""
    loaded = _load_and_validate_inputs(
        config_path=config_path,
        processed_dir=processed_dir,
        expected_series_sha256=expected_series_sha256,
        expected_meta_sha256=expected_meta_sha256,
    )
    return loaded.check_result


def _render_report(
    *,
    loaded: _LoadedInputs,
    command_line: str,
    git_sha: str,
    git_clean: bool,
    counts_by_tier: dict[str, CountSummary],
    not_screened: Sequence[SeriesStatus],
    change_points: Sequence[ChangePointRow],
    segments: Sequence[DriftSegmentRow],
    screened_no_cp: Sequence[str],
    calibration: Sequence[CalibrationRowResult],
) -> str:
    lines: list[str] = []

    # 1. Title and status line
    lines.append("# Natural-Drift Screening Report")
    lines.append("")
    lines.append("Status: pre-registered D-030 / D-032; single run")
    lines.append("")

    # 2. Provenance
    lines.append("## 2. Provenance")
    lines.append("")
    lines.append(f"- Command: `{command_line}`")
    lines.append(f"- Git commit SHA: `{git_sha}`")
    lines.append(f"- Git clean: `{git_clean}`")
    lines.append(f"- `series.parquet` SHA-256: `{loaded.series_sha256}`")
    lines.append(f"- `series_meta.parquet` SHA-256: `{loaded.meta_sha256}`")
    lines.append(f"- Python: `{platform.python_version()}`")
    lines.append(f"- NumPy: `{np.__version__}`")
    lines.append(f"- pandas: `{pd.__version__}`")
    lines.append(f"- ruptures: `{ruptures.__version__}`")
    lines.append("")

    # 3. Parameters
    lines.append("## 3. Parameters")
    lines.append("")
    lines.append(f"- `first_screened_tick`: {loaded.first_tick}")
    lines.append(f"- `D030_LAST_TICK`: {D030_LAST_TICK}")
    lines.append(f"- `D030_BLOCK_LENGTH`: {D030_BLOCK_LENGTH}")
    lines.append(f"- `D030_N_BLOCKS`: {D030_N_BLOCKS}")
    lines.append(f"- `D030_PELT_MODEL`: {D030_PELT_MODEL}")
    lines.append(f"- `D030_PELT_MIN_SIZE`: {D030_PELT_MIN_SIZE}")
    lines.append(f"- `D030_PELT_JUMP`: {D030_PELT_JUMP}")
    lines.append(f"- `D030_PENALTY_CONSTANT`: {D030_PENALTY_CONSTANT}")
    lines.append(f"- `D030_MAD_SCALE`: {D030_MAD_SCALE}")
    lines.append(f"- `D030_EFFECT_FLOOR`: {D030_EFFECT_FLOOR}")
    lines.append(f"- `D030_STRONG_FLOOR`: {D030_STRONG_FLOOR}")
    lines.append(f"- `D030_STRONG_SIGMA_MULTIPLE`: {D030_STRONG_SIGMA_MULTIPLE}")
    lines.append(f"- `D030_RECURRENCE_PERIOD`: {D030_RECURRENCE_PERIOD}")
    lines.append(f"- `D030_RECURRENCE_TOLERANCE`: {D030_RECURRENCE_TOLERANCE}")
    lines.append(f"- `D030_RECURRENCE_MULTIPLES`: {D030_RECURRENCE_MULTIPLES}")
    lines.append("")

    # 4. Data accounting
    lines.append("## 4. Data Accounting")
    lines.append("")
    degenerate_by_tier: dict[str, int] = {t: 0 for t in loaded.tier_order}
    for item in not_screened:
        if item.status == "degenerate":
            degenerate_by_tier[item.tier] = degenerate_by_tier.get(item.tier, 0) + 1

    screened_cp_tiers: dict[str, set[str]] = {t: set() for t in loaded.tier_order}
    for cp in change_points:
        screened_cp_tiers[cp.tier].add(cp.series_label)

    status_by_label = {_format_series_label(s.key): s for s in loaded.statuses}
    screened_no_cp_by_tier: dict[str, int] = {t: 0 for t in loaded.tier_order}
    for label in screened_no_cp:
        t = status_by_label[label].tier
        screened_no_cp_by_tier[t] += 1

    lines.append(
        "| Tier | Total | Screened (Non-Degenerate) | Screened (With CP) | Screened (No CP) | "
        "Degenerate | Introduction | Insufficient History |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    totals = {
        "total": 0,
        "screened": 0,
        "with_cp": 0,
        "no_cp": 0,
        "degenerate": 0,
        "introduction": 0,
        "insufficient_history": 0,
    }
    for tier in loaded.tier_order:
        rc = loaded.check_result.tier_reason_counts[tier]
        deg = degenerate_by_tier[tier]
        with_cp = len(screened_cp_tiers[tier])
        no_cp = screened_no_cp_by_tier[tier]
        scr = with_cp + no_cp
        tot = scr + deg + rc["introduction"] + rc["insufficient_history"]
        totals["total"] += tot
        totals["screened"] += scr
        totals["with_cp"] += with_cp
        totals["no_cp"] += no_cp
        totals["degenerate"] += deg
        totals["introduction"] += rc["introduction"]
        totals["insufficient_history"] += rc["insufficient_history"]
        lines.append(
            f"| {tier} | {tot} | {scr} | {with_cp} | {no_cp} | "
            f"{deg} | {rc['introduction']} | {rc['insufficient_history']} |"
        )
    lines.append(
        f"| all | {totals['total']} | {totals['screened']} | {totals['with_cp']} | "
        f"{totals['no_cp']} | {totals['degenerate']} | {totals['introduction']} | "
        f"{totals['insufficient_history']} |"
    )
    lines.append("")
    lines.append("### Not Screened Series")
    lines.append("")
    if not_screened:
        lines.append(
            "| Series | Tier | First Record Date | Observations Before First Screened Tick "
            "| Reason |"
        )
        lines.append("|---|---|---|---|---|")
        for item in not_screened:
            lines.append(
                f"| {_format_series_label(item.key)} | {item.tier} | {item.first_record_date} | "
                f"{item.obs_before_first_screened} | {item.status} |"
            )
    else:
        lines.append("None.")
    lines.append("")
    tail_start = D030_LAST_TICK + 1
    tail_end = len(loaded.axis) - 1
    lines.append(
        f"Note (D-030 3): ticks {tail_start}..{tail_end} are not screened, and no holiday "
        "removal is applied (limitation)."
    )
    lines.append("")

    # 5. Outcome
    lines.append("## 5. Outcome")
    lines.append("")
    lines.append("| Tier | N_qual | N_strong |")
    lines.append("|---|---|---|")
    for tier in (*loaded.tier_order, "all"):
        cs = counts_by_tier[tier]
        lines.append(f"| {tier} | {cs.n_qual} | {cs.n_strong} |")
    lines.append("")
    all_counts = counts_by_tier["all"]
    if all_counts.n_qual < D020_QUALIFYING_FLOOR:
        d020_line = (
            f"N_qual = {all_counts.n_qual}; the floor of {D020_QUALIFYING_FLOOR} is not met; "
            "natural drift is not the primary evaluation population; "
            "controlled injection on real series is primary."
        )
    else:
        d020_line = (
            f"N_qual = {all_counts.n_qual}; the floor of {D020_QUALIFYING_FLOOR} is met; "
            "natural drift is the primary evaluation population; "
            "controlled injection on real series is not primary."
        )
    lines.append(d020_line)
    lines.append("")
    lines.append(
        f"Note (D-030 7): N_qual >= {D020_QUALIFYING_FLOOR} can occur from false events alone, "
        "so both the all-events and the strong-only populations are reported."
    )
    lines.append("")

    # 6. Change points
    lines.append("## 6. Change Points")
    lines.append("")
    if change_points:
        lines.append(
            "| Series | Tier | Block | Tick | Date Range | Direction | Delta | Sigma Hat | "
            "Qualifying | Strong | Recurrent |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for cp in change_points:
            dir_str = "+1" if cp.direction > 0 else "-1"
            lines.append(
                f"| {cp.series_label} | {cp.tier} | {cp.block} | {cp.tick} | {cp.date_range} | "
                f"{dir_str} | {cp.delta:.4f} | {cp.sigma_hat:.4f} | {cp.qualifying} | "
                f"{cp.strong} | {cp.recurrent} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    # 7. Natural drift segments
    lines.append("## 7. Natural Drift Segments")
    lines.append("")
    if segments:
        lines.append("| Series | Tier | Start Tick | End Tick | Length | Direction | Strong |")
        lines.append("|---|---|---|---|---|---|---|")
        for seg in segments:
            dir_str = "+1" if seg.direction > 0 else "-1"
            lines.append(
                f"| {seg.series_label} | {seg.tier} | {seg.start_tick} | {seg.end_tick} | "
                f"{seg.length} | {dir_str} | {seg.strong} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    # 8. Screened series with no change point
    lines.append("## 8. Screened Series With No Change Point")
    lines.append("")
    if screened_no_cp:
        for label in screened_no_cp:
            lines.append(f"- {label}")
    else:
        lines.append("None.")
    lines.append("")

    # 9. Return days
    lines.append("## 9. Return Days")
    lines.append("")
    lines.append(
        f"- All series in screened window ({loaded.first_tick}..{D030_LAST_TICK}): "
        f"{loaded.check_result.return_days_all}"
    )
    lines.append(
        f"- Eligible series in screened window ({loaded.first_tick}..{D030_LAST_TICK}): "
        f"{loaded.check_result.return_days_eligible}"
    )
    lines.append("")

    # 10. Synthetic calibration table
    lines.append("## 10. Synthetic Calibration")
    lines.append("")
    lines.extend(format_calibration_table(calibration))
    lines.append("")
    reps = calibration[0].replicates if calibration else CALIBRATION_REPLICATES
    lines.append(
        f"Reproducible seeded calibration (D-032 10): {reps} replicates per row, "
        f"numpy.random.default_rng([{CALIBRATION_SEED}, row_index]); differences vs D-030 and "
        "coach reference figures are sampling variation."
    )
    lines.append("")

    # 11. Limitations
    lines.append("## 11. Limitations")
    lines.append("")
    lines.append(
        f"- Window and holidays (D-030 3): no holiday removal is applied to the block signal, "
        f"and ticks {tail_start}..{tail_end} are not screened."
    )
    lines.append(
        "- Seasonal-recurrence guard (D-030 6): seasonality visible in only one year is not "
        "caught, and a genuine event coinciding with a recurring one is excluded."
    )
    lines.append(
        f"- Floor sensitivity (D-030 7): N_qual >= {D020_QUALIFYING_FLOOR} can occur from false "
        "events alone, so both all non-recurrent qualifying events and strong events only "
        "are reported."
    )
    lines.append(
        "- Autocorrelation (D-030 8): events are level-shift candidates; autocorrelated series can "
        "produce spurious ones, and every false-positive or delay figure measured against these "
        "labels carries this caveat."
    )
    lines.append("")

    # 12. Exploratory
    lines.append("## 12. Exploratory")
    lines.append("")
    lines.append(
        "None. Any later analysis is a separate section labelled exploratory and cannot add, "
        "remove or alter a label."
    )
    lines.append("")
    return "\n".join(lines)


def run_screening(
    *,
    config_path: Path = Path("configs/project.yaml"),
    processed_dir: Path | None = None,
    output_path: Path = Path("docs/results/natural_drift_screening.md"),
    git_info: Callable[[Path], tuple[str, bool]] = _get_git_info,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
    calibration_replicates: int = CALIBRATION_REPLICATES,
    command_line: str | None = None,
) -> ScreeningOutcome:
    """Execute the full D-030 / D-032 natural-drift screening run and write the report."""
    loaded = _load_and_validate_inputs(
        config_path=config_path,
        processed_dir=processed_dir,
        expected_series_sha256=expected_series_sha256,
        expected_meta_sha256=expected_meta_sha256,
    )

    repo_root = config_path.resolve().parent.parent
    git_sha, git_clean = git_info(repo_root)
    if not git_clean:
        raise ScreeningStopError(
            "Git working tree is not clean; full screening requires a clean tree (D-032 11)"
        )
    if output_path.exists():
        raise ScreeningStopError(
            f"Output file already exists: {output_path}; refusing to overwrite (D-032 11)"
        )

    first_tick = loaded.first_tick
    expected_tick_count = D030_BLOCK_LENGTH * D030_N_BLOCKS
    expected_ticks = np.arange(first_tick, D030_LAST_TICK + 1, dtype=np.int64)

    window_df = cast(
        pd.DataFrame,
        loaded.series_df[
            (loaded.series_df["tick"] >= first_tick) & (loaded.series_df["tick"] <= D030_LAST_TICK)
        ],
    )
    grouped: dict[SeriesKey, pd.DataFrame] = {}
    for k_raw, grp in window_df.groupby(["category", "warehouse"], sort=False):
        k_pair = cast(tuple[object, object], k_raw)
        grouped[(str(k_pair[0]), str(k_pair[1]))] = grp.sort_values(by="tick", kind="mergesort")

    not_screened: list[SeriesStatus] = []
    screened_no_cp: list[str] = []
    change_point_rows: list[ChangePointRow] = []
    segment_rows: list[DriftSegmentRow] = []
    screens_with_tiers: list[tuple[str, SeriesScreen | None]] = []

    for status in loaded.statuses:
        if status.status != "eligible":
            not_screened.append(status)
            continue

        grp = grouped.get(status.key)
        if grp is None or len(grp) != expected_tick_count:
            actual_len = 0 if grp is None else len(grp)
            raise ScreeningStopError(
                f"Eligible series {_format_series_label(status.key)} has {actual_len} rows in "
                f"ticks {first_tick}..{D030_LAST_TICK}, expected {expected_tick_count}"
            )
        tick_arr = grp["tick"].to_numpy(dtype=np.int64)
        if not np.array_equal(tick_arr, expected_ticks):
            raise ScreeningStopError(
                f"Eligible series {_format_series_label(status.key)} is missing ticks in "
                f"{first_tick}..{D030_LAST_TICK}"
            )

        demand_arr: NDArray[np.int64] = grp["demand"].to_numpy(dtype=np.int64)
        x = block_signal(demand_arr)
        screen = screen_series(x)
        if screen is None:
            not_screened.append(
                SeriesStatus(
                    key=status.key,
                    tier=status.tier,
                    first_record_tick=status.first_record_tick,
                    first_record_date=status.first_record_date,
                    obs_before_first_screened=status.obs_before_first_screened,
                    status="degenerate",
                )
            )
            screens_with_tiers.append((status.tier, None))
            continue

        screens_with_tiers.append((status.tier, screen))
        label = _format_series_label(status.key)
        if not screen.events:
            screened_no_cp.append(label)
            continue

        for ev in screen.events:
            cp_tick = first_tick + D030_BLOCK_LENGTH * ev.block
            cp_end_tick = cp_tick + D030_BLOCK_LENGTH - 1
            date_start = cast(pd.Timestamp, loaded.axis[cp_tick]).strftime("%Y-%m-%d")
            date_end = cast(pd.Timestamp, loaded.axis[cp_end_tick]).strftime("%Y-%m-%d")
            change_point_rows.append(
                ChangePointRow(
                    series_label=label,
                    tier=status.tier,
                    block=ev.block,
                    tick=cp_tick,
                    date_range=f"{date_start}..{date_end}",
                    direction=ev.direction,
                    delta=ev.delta,
                    sigma_hat=screen.sigma.sigma_hat,
                    qualifying=ev.qualifying,
                    strong=ev.strong,
                    recurrent=ev.recurrent,
                )
            )
            if ev.qualifying and not ev.recurrent:
                seg_end_tick = first_tick + D030_BLOCK_LENGTH * ev.segment_end_block - 1
                seg_length = seg_end_tick - cp_tick + 1
                segment_rows.append(
                    DriftSegmentRow(
                        series_label=label,
                        tier=status.tier,
                        start_tick=cp_tick,
                        end_tick=seg_end_tick,
                        length=seg_length,
                        direction=ev.direction,
                        strong=ev.strong,
                    )
                )

    # Exact series accounting check across sections 4, 6, and 8 (D-032 12).
    all_labels = {_format_series_label(s.key) for s in loaded.statuses}
    sec4_labels = [_format_series_label(s.key) for s in not_screened]
    sec6_labels = {cp.series_label for cp in change_point_rows}
    sec8_labels = list(screened_no_cp)
    if len(sec4_labels) != len(set(sec4_labels)) or len(sec8_labels) != len(set(sec8_labels)):
        raise ScreeningStopError("Duplicate series detected in report accounting sections")
    sec4_set = set(sec4_labels)
    sec8_set = set(sec8_labels)
    if (sec4_set & sec6_labels) or (sec4_set & sec8_set) or (sec6_labels & sec8_set):
        raise ScreeningStopError("Series overlap detected across report accounting sections")
    if (sec4_set | sec6_labels | sec8_set) != all_labels:
        raise ScreeningStopError("Report accounting sections do not partition all series")

    counts_by_tier = summarize_counts(screens_with_tiers, tiers=loaded.tier_order)
    calibration = run_calibration(replicates=calibration_replicates)

    cmd_str = (
        command_line
        if command_line is not None
        else " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
    )
    markdown = _render_report(
        loaded=loaded,
        command_line=cmd_str,
        git_sha=git_sha,
        git_clean=git_clean,
        counts_by_tier=counts_by_tier,
        not_screened=not_screened,
        change_points=change_point_rows,
        segments=segment_rows,
        screened_no_cp=screened_no_cp,
        calibration=calibration,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrote_file = False
    try:
        output_path.write_text(markdown, encoding="utf-8", newline="\n")
        wrote_file = True
    except Exception:
        if wrote_file or output_path.exists():
            output_path.unlink(missing_ok=True)
        raise

    return ScreeningOutcome(
        check_result=loaded.check_result,
        counts_by_tier=counts_by_tier,
        change_points=tuple(change_point_rows),
        segments=tuple(segment_rows),
        not_screened=tuple(not_screened),
        screened_no_cp=tuple(screened_no_cp),
        calibration=calibration,
        markdown=markdown,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute pre-registered D-030 / D-032 natural-drift screening."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/natural_drift_screening.md"),
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    git_info: Callable[[Path], tuple[str, bool]] = _get_git_info,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
) -> int:
    """CLI entrypoint for D-030 / D-032 natural-drift screening."""
    args = _parse_args(argv)
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    cmd_str = " ".join(["scripts/screen_natural_drift.py", *arg_list])

    try:
        if args.check_only and args.calibration_only:
            raise ValueError("--check-only and --calibration-only are mutually exclusive")
        if args.calibration_only:
            results = run_calibration()
            print("\n".join(format_calibration_table(results)))
            return 0
        if args.check_only:
            check_res = run_check(
                config_path=args.config,
                processed_dir=args.processed_dir,
                expected_series_sha256=expected_series_sha256,
                expected_meta_sha256=expected_meta_sha256,
            )
            print(format_check_summary(check_res))
            return 0

        run_screening(
            config_path=args.config,
            processed_dir=args.processed_dir,
            output_path=args.output,
            git_info=git_info,
            expected_series_sha256=expected_series_sha256,
            expected_meta_sha256=expected_meta_sha256,
            command_line=cmd_str,
        )
        return 0
    except (ScreeningStopError, FileNotFoundError, ValueError) as exc:
        print(f"HARD STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
