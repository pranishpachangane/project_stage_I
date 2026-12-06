"""Typed evidence loaders for committed Stage I markdown reports."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TypeVar

from driftcl.dashboard.md_tables import (
    ReportFormatError,
    clean_cell,
    normalize_newlines,
    parse_ci,
    parse_float,
    parse_int,
    parse_mean_std,
    parse_pipe_table,
    read_text,
    split_sections,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Baseline benchmark dataclasses (docs/results/baseline_benchmark.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricEstimate:
    """Mean and optional across-seed standard deviation."""

    mean: float
    std: float | None


@dataclass(frozen=True)
class BaselineProvenance:
    """Provenance metadata for the M3 / M8a baseline benchmark report."""

    eval_start_tick: int
    last_tick: int
    neural_commit: str
    neural_git_clean: bool
    selected_model_sha256: str
    lightgbm_commit: str
    lightgbm_git_clean: bool
    selected_lightgbm_sha256: str
    lightgbm_version: str
    series_sha256: str
    series_meta_sha256: str


@dataclass(frozen=True)
class HeadlineBaselineRow:
    """One row from the core-tier headline benchmark table."""

    model: str
    n_runs: int
    seeds: tuple[int, ...]
    macro_mae: MetricEstimate
    pooled_rmse: MetricEstimate
    pooled_wape_pct: MetricEstimate
    macro_mase: MetricEstimate
    fits: int | None


@dataclass(frozen=True)
class PerTierMetricRow:
    """One row from a per-tier metric table (core, extended, sparse)."""

    model: str
    core: MetricEstimate
    extended: MetricEstimate
    sparse: MetricEstimate


@dataclass(frozen=True)
class BaselineRunRow:
    """One individual evaluation run row from baseline_benchmark.md."""

    model: str
    seed: int
    run_id: str
    core_macro_mase: float


@dataclass(frozen=True)
class LightGBMCandidateRow:
    """One candidate row from the M8a LightGBM warm-up selection table."""

    candidate: int
    num_leaves: int
    learning_rate: float
    n_estimators: int
    min_child_samples: int
    complexity_product: int
    val_core_macro_mase: float
    eligible: bool
    selected: bool
    run_id: str


@dataclass(frozen=True)
class ComputeTimingRow:
    """One row from the compute and timing-session reproducibility table."""

    model: str
    n_runs: int
    fit_wall_time_min_s: float
    fit_wall_time_median_s: float
    fit_wall_time_max_s: float
    spread_max_over_min: float
    optimizer_steps_total: int
    train_samples_total: int
    counters_footnoted: bool


@dataclass(frozen=True)
class BaselineBenchmarkReport:
    """Parsed contents of docs/results/baseline_benchmark.md."""

    source_path: Path
    provenance: BaselineProvenance
    headline: tuple[HeadlineBaselineRow, ...]
    per_tier_macro_mae: tuple[PerTierMetricRow, ...]
    per_tier_pooled_rmse: tuple[PerTierMetricRow, ...]
    per_tier_pooled_wape_pct: tuple[PerTierMetricRow, ...]
    per_tier_macro_mase: tuple[PerTierMetricRow, ...]
    runs: tuple[BaselineRunRow, ...]
    lightgbm_selection: tuple[LightGBMCandidateRow, ...]
    compute: tuple[ComputeTimingRow, ...]


# ---------------------------------------------------------------------------
# Forecast analysis dataclasses (docs/results/forecast_analysis.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastAnalysisProvenance:
    """Provenance metadata for the AN1 forecast analysis report."""

    command: str
    git_commit: str
    git_clean: bool
    series_sha256: str
    series_meta_sha256: str
    bootstrap_b: int
    bootstrap_seed: int
    block_lengths: tuple[int, ...]
    python_version: str
    numpy_version: str
    pandas_version: str


@dataclass(frozen=True)
class AnalysisRunIdRow:
    """One run-ID row from section 1 of forecast_analysis.md."""

    model: str
    seed: int
    run_id: str


@dataclass(frozen=True)
class GatePerRunRow:
    """One per-run gate verification row from section 2."""

    model: str
    seed: int
    run_id: str
    tier: str
    status: str
    recomputed_mae: float
    logged_mae: float
    recomputed_mase: float
    logged_mase: float
    series_count: int


@dataclass(frozen=True)
class GateSeedAverageRow:
    """One seed-average identity verification row from section 2."""

    model: str
    tier: str
    metric: str
    recomputed: float
    logged_mean: float
    relative_diff: float
    status: str


@dataclass(frozen=True)
class AnalysisHeadlineRow:
    """One seed-averaged headline row from section 3."""

    tier: str
    model: str
    macro_mase: float
    macro_mae: float
    n_valid_mase: int
    n_valid_mae: int


@dataclass(frozen=True)
class BootstrapDiffRow:
    """One paired moving-block bootstrap difference row from section 4."""

    metric: str
    tier: str
    model_a: str
    model_b: str
    point_diff: float
    ci_l20: tuple[float, float]
    ci_l5: tuple[float, float]
    ci_l60: tuple[float, float]
    label: str

    @property
    def pair(self) -> str:
        """Canonical 'A vs B' label."""
        return f"{self.model_a} vs {self.model_b}"


@dataclass(frozen=True)
class InterpretationRow:
    """One L=20 interpretation rule row from section 5."""

    tier: str
    model_a: str
    model_b: str
    mae_class: str
    mase_class: str
    label: str

    @property
    def pair(self) -> str:
        """Canonical 'A vs B' label."""
        return f"{self.model_a} vs {self.model_b}"


@dataclass(frozen=True)
class OverTimeMaseRow:
    """One calendar-year macro-MASE row from section 6."""

    tier: str
    year: int
    model: str
    macro_mase: float
    n_included: int
    diff_to_static: float


@dataclass(frozen=True)
class MaseScaleDistributionRow:
    """One frozen scale / scale-over-volume quantile row from section 7."""

    tier: str
    statistic: str
    n_included: int
    min_val: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    max_val: float


@dataclass(frozen=True)
class MaseConcentrationRow:
    """One per-series MASE concentration row from section 7."""

    tier: str
    model: str
    n_included: int
    top3_share: float
    median_mase: float


@dataclass(frozen=True)
class PairwiseWinCountRow:
    """One pairwise MAE win-count row from section 7."""

    tier: str
    model_a: str
    model_b: str
    a_lower: int
    b_lower: int
    ties: int

    @property
    def pair(self) -> str:
        """Canonical 'A vs B' label."""
        return f"{self.model_a} vs {self.model_b}"


@dataclass(frozen=True)
class LowerVolumeSpearmanRow:
    """One Spearman correlation row from section 8."""

    role: str
    model_a: str
    model_b: str
    rho_point: float
    n_used: int
    n_dropped: int
    ci_l20: tuple[float, float]
    ci_l5: tuple[float, float]
    ci_l60: tuple[float, float]
    nan_samples_l20: int
    nan_samples_l5: int
    nan_samples_l60: int
    verdict: str

    @property
    def pair(self) -> str:
        """Canonical 'A vs B' label."""
        return f"{self.model_a} vs {self.model_b}"


@dataclass(frozen=True)
class LowerVolumeTierMedianRow:
    """One per-tier median r_s row from section 8."""

    tier: str
    model_a: str
    model_b: str
    median_r_s: float
    n_valid: int

    @property
    def pair(self) -> str:
        """Canonical 'A vs B' label."""
        return f"{self.model_a} vs {self.model_b}"


@dataclass(frozen=True)
class ForecastAnalysisReport:
    """Parsed contents of docs/results/forecast_analysis.md."""

    source_path: Path
    provenance: ForecastAnalysisProvenance
    run_ids: tuple[AnalysisRunIdRow, ...]
    gate_per_run: tuple[GatePerRunRow, ...]
    gate_seed_average: tuple[GateSeedAverageRow, ...]
    headline: tuple[AnalysisHeadlineRow, ...]
    bootstrap: tuple[BootstrapDiffRow, ...]
    interpretation: tuple[InterpretationRow, ...]
    over_time: tuple[OverTimeMaseRow, ...]
    mase_scale_distributions: tuple[MaseScaleDistributionRow, ...]
    mase_concentration: tuple[MaseConcentrationRow, ...]
    pairwise_win_counts: tuple[PairwiseWinCountRow, ...]
    lower_volume_spearman: tuple[LowerVolumeSpearmanRow, ...]
    lower_volume_tier_medians: tuple[LowerVolumeTierMedianRow, ...]


# ---------------------------------------------------------------------------
# Natural-drift screening dataclasses (docs/results/natural_drift_screening.md)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScreeningProvenance:
    """Provenance metadata for the M5-1c natural-drift screening report."""

    command: str
    git_commit: str
    git_clean: bool
    series_sha256: str
    series_meta_sha256: str
    python_version: str
    numpy_version: str
    pandas_version: str
    ruptures_version: str


@dataclass(frozen=True)
class ScreeningParameters:
    """Frozen protocol parameters from section 3 of natural_drift_screening.md."""

    first_screened_tick: int
    last_tick: int
    block_length: int
    n_blocks: int
    pelt_model: str
    pelt_min_size: int
    pelt_jump: int
    penalty_constant: float
    mad_scale: float
    effect_floor: float
    strong_floor: float
    strong_sigma_multiple: float
    recurrence_period: int
    recurrence_tolerance: int
    recurrence_multiples: tuple[int, ...]


@dataclass(frozen=True)
class ScreeningAccountingRow:
    """One tier row from section 4 Data Accounting."""

    tier: str
    total: int
    screened_non_degenerate: int
    screened_with_cp: int
    screened_no_cp: int
    degenerate: int
    introduction: int
    insufficient_history: int


@dataclass(frozen=True)
class NotScreenedSeriesRow:
    """One unscreened series row from section 4 Not Screened Series."""

    series: str
    tier: str
    first_record_date: date
    observations_before_first_screened_tick: int
    reason: str


@dataclass(frozen=True)
class ScreeningOutcomeRow:
    """One tier outcome row from section 5."""

    tier: str
    n_qual: int
    n_strong: int


@dataclass(frozen=True)
class ChangePointRow:
    """One detected Pelt change point from section 6."""

    series: str
    tier: str
    block: int
    tick: int
    date_start: date
    date_end: date
    direction: int
    delta: float
    sigma_hat: float
    qualifying: bool
    strong: bool
    recurrent: bool


@dataclass(frozen=True)
class NaturalDriftSegmentRow:
    """One natural drift segment from section 7."""

    series: str
    tier: str
    start_tick: int
    end_tick: int
    length: int
    direction: int
    strong: bool


@dataclass(frozen=True)
class ReturnDaysSummary:
    """Return-day counts in the screened window from section 9."""

    window_start_tick: int
    window_end_tick: int
    all_series: int
    eligible_series: int


@dataclass(frozen=True)
class CalibrationRow:
    """One synthetic calibration row from section 10."""

    row: str
    measured_pct: float
    d030_pct: float
    coach_reference_pct: float


@dataclass(frozen=True)
class ScreeningLimitation:
    """One declared limitation from section 11."""

    topic: str
    detail: str


@dataclass(frozen=True)
class NaturalDriftScreeningReport:
    """Parsed contents of docs/results/natural_drift_screening.md."""

    source_path: Path
    provenance: ScreeningProvenance
    parameters: ScreeningParameters
    accounting: tuple[ScreeningAccountingRow, ...]
    not_screened_series: tuple[NotScreenedSeriesRow, ...]
    outcome: tuple[ScreeningOutcomeRow, ...]
    outcome_statement: str
    change_points: tuple[ChangePointRow, ...]
    segments: tuple[NaturalDriftSegmentRow, ...]
    series_without_cp: tuple[str, ...]
    return_days: ReturnDaysSummary
    calibration: tuple[CalibrationRow, ...]
    limitations: tuple[ScreeningLimitation, ...]

    def events(self) -> tuple[ChangePointRow, ...]:
        """Return qualifying, non-recurrent change-point events."""
        return tuple(cp for cp in self.change_points if cp.qualifying and not cp.recurrent)

    def qualifying_recurrent(self) -> tuple[ChangePointRow, ...]:
        """Return qualifying change points flagged as recurrent."""
        return tuple(cp for cp in self.change_points if cp.qualifying and cp.recurrent)

    def non_qualifying(self) -> tuple[ChangePointRow, ...]:
        """Return change points that failed the qualifying effect-size test."""
        return tuple(cp for cp in self.change_points if not cp.qualifying)


# ---------------------------------------------------------------------------
# Internal parsing helpers
# ---------------------------------------------------------------------------


def _require_section(
    sections: dict[str, str],
    heading: str,
    *,
    file_name: str,
) -> str:
    if heading not in sections:
        raise ReportFormatError(file_name, heading, "missing required section")
    return sections[heading]


def _require_regex(
    pattern: str,
    text: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
    flags: int = re.MULTILINE,
) -> re.Match[str]:
    match = re.search(pattern, text, flags=flags)
    if match is None:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"missing or malformed field {field_name!r}",
        )
    return match


def _parse_required_int(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> int:
    try:
        value = parse_int(raw)
    except ValueError as exc:
        raise ReportFormatError(file_name, section_heading, f"{field_name}: {exc}") from exc
    if value is None:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"{field_name}: unexpected 'N/A'",
        )
    return value


def _parse_optional_int(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> int | None:
    try:
        return parse_int(raw)
    except ValueError as exc:
        raise ReportFormatError(file_name, section_heading, f"{field_name}: {exc}") from exc


def _parse_required_float(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> float:
    try:
        value = parse_float(raw)
    except ValueError as exc:
        raise ReportFormatError(file_name, section_heading, f"{field_name}: {exc}") from exc
    if value is None:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"{field_name}: unexpected 'N/A'",
        )
    return value


def _parse_metric_estimate(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> MetricEstimate:
    try:
        mean_val, std_val = parse_mean_std(raw)
    except ValueError as exc:
        raise ReportFormatError(file_name, section_heading, f"{field_name}: {exc}") from exc
    return MetricEstimate(mean=mean_val, std=std_val)


def _parse_required_ci(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> tuple[float, float]:
    try:
        return parse_ci(raw)
    except ValueError as exc:
        raise ReportFormatError(file_name, section_heading, f"{field_name}: {exc}") from exc


def _parse_bool_tf(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> bool:
    cleaned = clean_cell(raw).lower()
    if cleaned == "true":
        return True
    if cleaned == "false":
        return False
    raise ReportFormatError(
        file_name,
        section_heading,
        f"{field_name}: expected True/False, got {raw!r}",
    )


def _parse_yes_no(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> bool:
    cleaned = clean_cell(raw)
    if cleaned == "Yes" or cleaned.startswith("Yes "):
        return True
    if cleaned == "No" or cleaned.startswith("No "):
        return False
    raise ReportFormatError(
        file_name,
        section_heading,
        f"{field_name}: expected Yes/No flag, got {raw!r}",
    )


def _parse_pair(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
) -> tuple[str, str]:
    cleaned = clean_cell(raw)
    parts = cleaned.split(" vs ")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ReportFormatError(
            file_name,
            section_heading,
            f"expected 'A vs B' pair, got {raw!r}",
        )
    return parts[0].strip(), parts[1].strip()


def _parse_date_iso(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> date:
    cleaned = clean_cell(raw)
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"{field_name}: invalid ISO date {raw!r}",
        ) from exc


def _parse_int_tuple(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
    field_name: str,
) -> tuple[int, ...]:
    cleaned = clean_cell(raw).strip("[]()")
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if not parts:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"{field_name}: empty integer list {raw!r}",
        )
    return tuple(
        _parse_required_int(
            part,
            file_name=file_name,
            section_heading=section_heading,
            field_name=field_name,
        )
        for part in parts
    )


def _parse_table_rows(
    body: str,
    expected_headers: Sequence[str],
    row_builder: Callable[[tuple[str, ...]], T],
    *,
    file_name: str,
    section_heading: str,
) -> tuple[T, ...]:
    raw_rows = parse_pipe_table(
        body,
        expected_headers,
        file_name=file_name,
        section_heading=section_heading,
    )
    return tuple(row_builder(row) for row in raw_rows)


def _body_before_subsections(body: str) -> str:
    lines: list[str] = []
    for line in normalize_newlines(body).split("\n"):
        if line.startswith("### "):
            break
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Baseline benchmark loader
# ---------------------------------------------------------------------------


def _parse_baseline_provenance(body: str, *, file_name: str) -> BaselineProvenance:
    heading = "Benchmark Environment & Provenance"
    eval_start = _parse_required_int(
        _require_regex(
            r"`eval_start_tick`:\s*(\d+)",
            body,
            file_name=file_name,
            section_heading=heading,
            field_name="eval_start_tick",
        ).group(1),
        file_name=file_name,
        section_heading=heading,
        field_name="eval_start_tick",
    )
    last_tick = _parse_required_int(
        _require_regex(
            r"Last tick:\s*(\d+)",
            body,
            file_name=file_name,
            section_heading=heading,
            field_name="last_tick",
        ).group(1),
        file_name=file_name,
        section_heading=heading,
        field_name="last_tick",
    )

    neural_block = _require_regex(
        r"\*\*Code version and state \(M3 neural runs\)\*\*:(.*?)(?=\n-\s+\*\*|\Z)",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="M3 neural code block",
        flags=re.DOTALL,
    ).group(1)
    neural_commit = _require_regex(
        r"Git commit:\s*`([0-9a-fA-F]+)`",
        neural_block,
        file_name=file_name,
        section_heading=heading,
        field_name="neural_commit",
    ).group(1)
    neural_clean = _parse_bool_tf(
        _require_regex(
            r"git_clean\s*=\s*(true|false)",
            neural_block,
            file_name=file_name,
            section_heading=heading,
            field_name="neural_git_clean",
            flags=re.IGNORECASE,
        ).group(1),
        file_name=file_name,
        section_heading=heading,
        field_name="neural_git_clean",
    )
    selected_model_sha = _require_regex(
        r"`selected_model_sha256`:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="selected_model_sha256",
    ).group(1)

    lgbm_block = _require_regex(
        r"\*\*Code version and state \(M8a LightGBM runs\)\*\*:(.*?)(?=\n-\s+\*\*|\Z)",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="M8a LightGBM code block",
        flags=re.DOTALL,
    ).group(1)
    lgbm_commit = _require_regex(
        r"Git commit:\s*`([0-9a-fA-F]+)`",
        lgbm_block,
        file_name=file_name,
        section_heading=heading,
        field_name="lightgbm_commit",
    ).group(1)
    lgbm_clean = _parse_bool_tf(
        _require_regex(
            r"git_clean\s*=\s*(true|false)",
            lgbm_block,
            file_name=file_name,
            section_heading=heading,
            field_name="lightgbm_git_clean",
            flags=re.IGNORECASE,
        ).group(1),
        file_name=file_name,
        section_heading=heading,
        field_name="lightgbm_git_clean",
    )
    selected_lgbm_sha = _require_regex(
        r"`selected_lightgbm_sha256`:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="selected_lightgbm_sha256",
    ).group(1)
    lgbm_version = _require_regex(
        r"LightGBM version:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="lightgbm_version",
    ).group(1)

    series_sha = _require_regex(
        r"`series\.parquet`:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series_sha256",
    ).group(1)
    series_meta_sha = _require_regex(
        r"`series_meta\.parquet`:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series_meta_sha256",
    ).group(1)

    return BaselineProvenance(
        eval_start_tick=eval_start,
        last_tick=last_tick,
        neural_commit=neural_commit,
        neural_git_clean=neural_clean,
        selected_model_sha256=selected_model_sha,
        lightgbm_commit=lgbm_commit,
        lightgbm_git_clean=lgbm_clean,
        selected_lightgbm_sha256=selected_lgbm_sha,
        lightgbm_version=lgbm_version,
        series_sha256=series_sha,
        series_meta_sha256=series_meta_sha,
    )


def parse_baseline_benchmark(
    text: str,
    *,
    source_path: Path,
) -> BaselineBenchmarkReport:
    """Parse baseline benchmark markdown text into typed frozen dataclasses."""
    file_name = source_path.name
    sections = split_sections(text, level=2, file_name=file_name)

    headline_heading = "Headline Results"
    headline_body = _require_section(sections, headline_heading, file_name=file_name)
    headline = _parse_table_rows(
        headline_body,
        [
            "Model",
            "N Runs",
            "Seeds",
            "Macro-MAE",
            "Pooled RMSE",
            "Pooled WAPE (%)",
            "Macro-MASE",
            "Fits",
        ],
        lambda r: HeadlineBaselineRow(
            model=clean_cell(r[0]),
            n_runs=_parse_required_int(
                r[1], file_name=file_name, section_heading=headline_heading, field_name="N Runs"
            ),
            seeds=_parse_int_tuple(
                r[2], file_name=file_name, section_heading=headline_heading, field_name="Seeds"
            ),
            macro_mae=_parse_metric_estimate(
                r[3],
                file_name=file_name,
                section_heading=headline_heading,
                field_name="Macro-MAE",
            ),
            pooled_rmse=_parse_metric_estimate(
                r[4],
                file_name=file_name,
                section_heading=headline_heading,
                field_name="Pooled RMSE",
            ),
            pooled_wape_pct=_parse_metric_estimate(
                r[5],
                file_name=file_name,
                section_heading=headline_heading,
                field_name="Pooled WAPE (%)",
            ),
            macro_mase=_parse_metric_estimate(
                r[6],
                file_name=file_name,
                section_heading=headline_heading,
                field_name="Macro-MASE",
            ),
            fits=_parse_optional_int(
                r[7], file_name=file_name, section_heading=headline_heading, field_name="Fits"
            ),
        ),
        file_name=file_name,
        section_heading=headline_heading,
    )

    runs_heading = "Evaluation Run Details"
    runs_body = _require_section(sections, runs_heading, file_name=file_name)
    runs = _parse_table_rows(
        runs_body,
        ["Model", "Seed", "Run ID", "Core Macro-MASE"],
        lambda r: BaselineRunRow(
            model=clean_cell(r[0]),
            seed=_parse_required_int(
                r[1], file_name=file_name, section_heading=runs_heading, field_name="Seed"
            ),
            run_id=clean_cell(r[2]),
            core_macro_mase=_parse_required_float(
                r[3],
                file_name=file_name,
                section_heading=runs_heading,
                field_name="Core Macro-MASE",
            ),
        ),
        file_name=file_name,
        section_heading=runs_heading,
    )

    prov_body = _require_section(
        sections, "Benchmark Environment & Provenance", file_name=file_name
    )
    provenance = _parse_baseline_provenance(prov_body, file_name=file_name)

    per_tier_body = _require_section(sections, "Per-Tier Results", file_name=file_name)
    per_tier_sections = split_sections(per_tier_body, level=3, file_name=file_name)
    per_tier_headers = [
        "Model",
        "Core (41 series)",
        "Extended (22 series)",
        "Sparse (31 series)",
    ]

    def _parse_tier_metric(sub_heading: str) -> tuple[PerTierMetricRow, ...]:
        sub_body = _require_section(per_tier_sections, sub_heading, file_name=file_name)
        full_heading = f"Per-Tier Results / {sub_heading}"
        return _parse_table_rows(
            sub_body,
            per_tier_headers,
            lambda r: PerTierMetricRow(
                model=clean_cell(r[0]),
                core=_parse_metric_estimate(
                    r[1], file_name=file_name, section_heading=full_heading, field_name="Core"
                ),
                extended=_parse_metric_estimate(
                    r[2],
                    file_name=file_name,
                    section_heading=full_heading,
                    field_name="Extended",
                ),
                sparse=_parse_metric_estimate(
                    r[3], file_name=file_name, section_heading=full_heading, field_name="Sparse"
                ),
            ),
            file_name=file_name,
            section_heading=full_heading,
        )

    per_tier_macro_mae = _parse_tier_metric("Macro-MAE")
    per_tier_pooled_rmse = _parse_tier_metric("Pooled RMSE")
    per_tier_pooled_wape = _parse_tier_metric("Pooled WAPE (%)")
    per_tier_macro_mase = _parse_tier_metric("Macro-MASE")

    sel_heading = "LightGBM Selection (M8a)"
    sel_body = _require_section(sections, sel_heading, file_name=file_name)
    lightgbm_selection = _parse_table_rows(
        sel_body,
        [
            "Candidate",
            "num_leaves",
            "learning_rate",
            "n_estimators",
            "min_child_samples",
            "Complexity Product",
            "Val Core Macro-MASE",
            "Eligible (<= 2% tol)",
            "Selected",
            "MLflow Run ID",
        ],
        lambda r: LightGBMCandidateRow(
            candidate=_parse_required_int(
                r[0], file_name=file_name, section_heading=sel_heading, field_name="Candidate"
            ),
            num_leaves=_parse_required_int(
                r[1], file_name=file_name, section_heading=sel_heading, field_name="num_leaves"
            ),
            learning_rate=_parse_required_float(
                r[2], file_name=file_name, section_heading=sel_heading, field_name="learning_rate"
            ),
            n_estimators=_parse_required_int(
                r[3], file_name=file_name, section_heading=sel_heading, field_name="n_estimators"
            ),
            min_child_samples=_parse_required_int(
                r[4],
                file_name=file_name,
                section_heading=sel_heading,
                field_name="min_child_samples",
            ),
            complexity_product=_parse_required_int(
                r[5],
                file_name=file_name,
                section_heading=sel_heading,
                field_name="Complexity Product",
            ),
            val_core_macro_mase=_parse_required_float(
                r[6],
                file_name=file_name,
                section_heading=sel_heading,
                field_name="Val Core Macro-MASE",
            ),
            eligible=_parse_yes_no(
                r[7],
                file_name=file_name,
                section_heading=sel_heading,
                field_name="Eligible (<= 2% tol)",
            ),
            selected=_parse_yes_no(
                r[8], file_name=file_name, section_heading=sel_heading, field_name="Selected"
            ),
            run_id=clean_cell(r[9]),
        ),
        file_name=file_name,
        section_heading=sel_heading,
    )

    compute_heading = "Compute and Reproducibility (Timing Session)"
    compute_body = _require_section(sections, compute_heading, file_name=file_name)
    compute = _parse_table_rows(
        compute_body,
        [
            "Model",
            "N",
            "Fit Wall Time Min (s)",
            "Fit Wall Time Median (s)",
            "Fit Wall Time Max (s)",
            "Spread (Max/Min)",
            "Optimizer Steps Total",
            "Train Samples Total",
        ],
        lambda r: ComputeTimingRow(
            model=clean_cell(r[0]),
            n_runs=_parse_required_int(
                r[1], file_name=file_name, section_heading=compute_heading, field_name="N"
            ),
            fit_wall_time_min_s=_parse_required_float(
                r[2],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Fit Wall Time Min (s)",
            ),
            fit_wall_time_median_s=_parse_required_float(
                r[3],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Fit Wall Time Median (s)",
            ),
            fit_wall_time_max_s=_parse_required_float(
                r[4],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Fit Wall Time Max (s)",
            ),
            spread_max_over_min=_parse_required_float(
                r[5],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Spread (Max/Min)",
            ),
            optimizer_steps_total=_parse_required_int(
                r[6],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Optimizer Steps Total",
            ),
            train_samples_total=_parse_required_int(
                r[7],
                file_name=file_name,
                section_heading=compute_heading,
                field_name="Train Samples Total",
            ),
            counters_footnoted=(clean_cell(r[6]).endswith("*") or clean_cell(r[7]).endswith("*")),
        ),
        file_name=file_name,
        section_heading=compute_heading,
    )

    return BaselineBenchmarkReport(
        source_path=source_path,
        provenance=provenance,
        headline=headline,
        per_tier_macro_mae=per_tier_macro_mae,
        per_tier_pooled_rmse=per_tier_pooled_rmse,
        per_tier_pooled_wape_pct=per_tier_pooled_wape,
        per_tier_macro_mase=per_tier_macro_mase,
        runs=runs,
        lightgbm_selection=lightgbm_selection,
        compute=compute,
    )


def load_baseline_benchmark(path: str | Path) -> BaselineBenchmarkReport:
    """Load and parse docs/results/baseline_benchmark.md."""
    resolved = Path(path)
    return parse_baseline_benchmark(read_text(resolved), source_path=resolved)


# ---------------------------------------------------------------------------
# Forecast analysis loader
# ---------------------------------------------------------------------------


def _parse_forecast_provenance(body: str, *, file_name: str) -> ForecastAnalysisProvenance:
    heading = "1. Provenance"
    command = _require_regex(
        r"^-\s+Command:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Command",
    ).group(1)
    commit_match = _require_regex(
        r"^-\s+Git commit SHA:\s*`([0-9a-fA-F]+)`\s*\(clean:\s*`(True|False)`\)",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Git commit SHA",
    )
    series_sha = _require_regex(
        r"^-\s+Data `series\.parquet` SHA-256:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series.parquet SHA-256",
    ).group(1)
    series_meta_sha = _require_regex(
        r"^-\s+Data `series_meta\.parquet` SHA-256:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series_meta.parquet SHA-256",
    ).group(1)
    boot_match = _require_regex(
        r"^-\s+Bootstrap settings:\s*B=(\d+),\s*seed=(\d+),\s*block_lengths=\[([^\]]+)\]",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Bootstrap settings",
    )
    versions_match = _require_regex(
        r"^-\s+Runtime versions:\s*python=([^,\s]+),\s*numpy=([^,\s]+),\s*pandas=([^\s]+)",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Runtime versions",
    )

    return ForecastAnalysisProvenance(
        command=command,
        git_commit=commit_match.group(1),
        git_clean=_parse_bool_tf(
            commit_match.group(2),
            file_name=file_name,
            section_heading=heading,
            field_name="git_clean",
        ),
        series_sha256=series_sha,
        series_meta_sha256=series_meta_sha,
        bootstrap_b=_parse_required_int(
            boot_match.group(1),
            file_name=file_name,
            section_heading=heading,
            field_name="bootstrap_b",
        ),
        bootstrap_seed=_parse_required_int(
            boot_match.group(2),
            file_name=file_name,
            section_heading=heading,
            field_name="bootstrap_seed",
        ),
        block_lengths=_parse_int_tuple(
            boot_match.group(3),
            file_name=file_name,
            section_heading=heading,
            field_name="block_lengths",
        ),
        python_version=versions_match.group(1),
        numpy_version=versions_match.group(2),
        pandas_version=versions_match.group(3),
    )


def _parse_nan_samples_triple(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
) -> tuple[int, int, int]:
    cleaned = clean_cell(raw)
    parts = cleaned.split("/")
    if len(parts) != 3:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"expected 'a/b/c' NaN sample counts, got {raw!r}",
        )
    return (
        _parse_required_int(
            parts[0], file_name=file_name, section_heading=section_heading, field_name="nan_l20"
        ),
        _parse_required_int(
            parts[1], file_name=file_name, section_heading=section_heading, field_name="nan_l5"
        ),
        _parse_required_int(
            parts[2], file_name=file_name, section_heading=section_heading, field_name="nan_l60"
        ),
    )


def _parse_tier_label(heading: str, *, file_name: str, parent_heading: str) -> str:
    if not heading.startswith("Tier: "):
        raise ReportFormatError(
            file_name,
            f"{parent_heading} / {heading}",
            f"expected 'Tier: <name>' heading, got {heading!r}",
        )
    tier = heading.removeprefix("Tier: ").strip()
    if not tier:
        raise ReportFormatError(
            file_name,
            f"{parent_heading} / {heading}",
            "empty tier name",
        )
    return tier


def parse_forecast_analysis(
    text: str,
    *,
    source_path: Path,
) -> ForecastAnalysisReport:
    """Parse forecast analysis markdown text into typed frozen dataclasses."""
    file_name = source_path.name
    sections = split_sections(text, level=2, file_name=file_name)

    sec1 = _require_section(sections, "1. Provenance", file_name=file_name)
    provenance = _parse_forecast_provenance(_body_before_subsections(sec1), file_name=file_name)
    sec1_subs = split_sections(sec1, level=3, file_name=file_name)
    run_ids_heading = "Run IDs"
    run_ids_body = _require_section(sec1_subs, run_ids_heading, file_name=file_name)
    run_ids = _parse_table_rows(
        run_ids_body,
        ["Model", "Seed", "Run ID"],
        lambda r: AnalysisRunIdRow(
            model=clean_cell(r[0]),
            seed=_parse_required_int(
                r[1], file_name=file_name, section_heading=run_ids_heading, field_name="Seed"
            ),
            run_id=clean_cell(r[2]),
        ),
        file_name=file_name,
        section_heading=run_ids_heading,
    )

    sec2 = _require_section(sections, "2. Gate", file_name=file_name)
    sec2_subs = split_sections(sec2, level=3, file_name=file_name)
    gate_per_run_heading = "Per-Run Verification (Recomputed vs Logged, rtol=1e-9)"
    gate_per_run = _parse_table_rows(
        _require_section(sec2_subs, gate_per_run_heading, file_name=file_name),
        [
            "Model",
            "Seed",
            "Run ID",
            "Tier",
            "Status",
            "Recomputed MAE",
            "Logged MAE",
            "Recomputed MASE",
            "Logged MASE",
            "Series Count",
        ],
        lambda r: GatePerRunRow(
            model=clean_cell(r[0]),
            seed=_parse_required_int(
                r[1], file_name=file_name, section_heading=gate_per_run_heading, field_name="Seed"
            ),
            run_id=clean_cell(r[2]),
            tier=clean_cell(r[3]),
            status=clean_cell(r[4]),
            recomputed_mae=_parse_required_float(
                r[5],
                file_name=file_name,
                section_heading=gate_per_run_heading,
                field_name="Recomputed MAE",
            ),
            logged_mae=_parse_required_float(
                r[6],
                file_name=file_name,
                section_heading=gate_per_run_heading,
                field_name="Logged MAE",
            ),
            recomputed_mase=_parse_required_float(
                r[7],
                file_name=file_name,
                section_heading=gate_per_run_heading,
                field_name="Recomputed MASE",
            ),
            logged_mase=_parse_required_float(
                r[8],
                file_name=file_name,
                section_heading=gate_per_run_heading,
                field_name="Logged MASE",
            ),
            series_count=_parse_required_int(
                r[9],
                file_name=file_name,
                section_heading=gate_per_run_heading,
                field_name="Series Count",
            ),
        ),
        file_name=file_name,
        section_heading=gate_per_run_heading,
    )

    gate_seed_heading = "Seed-Average Identity Verification (rtol=1e-9)"
    gate_seed_average = _parse_table_rows(
        _require_section(sec2_subs, gate_seed_heading, file_name=file_name),
        ["Model", "Tier", "Metric", "Recomputed", "Logged Mean", "Relative Diff", "Status"],
        lambda r: GateSeedAverageRow(
            model=clean_cell(r[0]),
            tier=clean_cell(r[1]),
            metric=clean_cell(r[2]),
            recomputed=_parse_required_float(
                r[3],
                file_name=file_name,
                section_heading=gate_seed_heading,
                field_name="Recomputed",
            ),
            logged_mean=_parse_required_float(
                r[4],
                file_name=file_name,
                section_heading=gate_seed_heading,
                field_name="Logged Mean",
            ),
            relative_diff=_parse_required_float(
                r[5],
                file_name=file_name,
                section_heading=gate_seed_heading,
                field_name="Relative Diff",
            ),
            status=clean_cell(r[6]),
        ),
        file_name=file_name,
        section_heading=gate_seed_heading,
    )

    sec3_heading = "3. Headline (Seed-Averaged)"
    headline = _parse_table_rows(
        _require_section(sections, sec3_heading, file_name=file_name),
        ["Tier", "Model", "Macro-MASE", "Macro-MAE", "N Valid MASE", "N Valid MAE"],
        lambda r: AnalysisHeadlineRow(
            tier=clean_cell(r[0]),
            model=clean_cell(r[1]),
            macro_mase=_parse_required_float(
                r[2], file_name=file_name, section_heading=sec3_heading, field_name="Macro-MASE"
            ),
            macro_mae=_parse_required_float(
                r[3], file_name=file_name, section_heading=sec3_heading, field_name="Macro-MAE"
            ),
            n_valid_mase=_parse_required_int(
                r[4], file_name=file_name, section_heading=sec3_heading, field_name="N Valid MASE"
            ),
            n_valid_mae=_parse_required_int(
                r[5], file_name=file_name, section_heading=sec3_heading, field_name="N Valid MAE"
            ),
        ),
        file_name=file_name,
        section_heading=sec3_heading,
    )

    sec4_heading = "4. Paired Block Bootstrap"
    sec4 = _require_section(sections, sec4_heading, file_name=file_name)
    sec4_subs = split_sections(sec4, level=3, file_name=file_name)
    metric_headings = (
        ("Macro-MASE Differences (A minus B)", "macro_mase"),
        ("Macro-MAE Differences (A minus B)", "macro_mae"),
    )
    bootstrap_rows: list[BootstrapDiffRow] = []
    bootstrap_headers = [
        "Pair (A vs B)",
        "Point Diff",
        "95% CI (L=20)",
        "95% CI (L=5)",
        "95% CI (L=60)",
        "Label",
    ]
    for metric_heading, metric_key in metric_headings:
        metric_body = _require_section(sec4_subs, metric_heading, file_name=file_name)
        tier_subs = split_sections(metric_body, level=4, file_name=file_name)
        if not tier_subs:
            raise ReportFormatError(
                file_name,
                f"{sec4_heading} / {metric_heading}",
                "missing tier subsections",
            )
        for tier_heading, tier_body in tier_subs.items():
            tier = _parse_tier_label(
                tier_heading,
                file_name=file_name,
                parent_heading=f"{sec4_heading} / {metric_heading}",
            )
            full_heading = f"{sec4_heading} / {metric_heading} / {tier_heading}"

            def _build_bootstrap_row(
                r: tuple[str, ...],
                *,
                metric_name: str = metric_key,
                tier_name: str = tier,
                ctx: str = full_heading,
            ) -> BootstrapDiffRow:
                model_a, model_b = _parse_pair(r[0], file_name=file_name, section_heading=ctx)
                return BootstrapDiffRow(
                    metric=metric_name,
                    tier=tier_name,
                    model_a=model_a,
                    model_b=model_b,
                    point_diff=_parse_required_float(
                        r[1], file_name=file_name, section_heading=ctx, field_name="Point Diff"
                    ),
                    ci_l20=_parse_required_ci(
                        r[2], file_name=file_name, section_heading=ctx, field_name="95% CI (L=20)"
                    ),
                    ci_l5=_parse_required_ci(
                        r[3], file_name=file_name, section_heading=ctx, field_name="95% CI (L=5)"
                    ),
                    ci_l60=_parse_required_ci(
                        r[4], file_name=file_name, section_heading=ctx, field_name="95% CI (L=60)"
                    ),
                    label=clean_cell(r[5]),
                )

            bootstrap_rows.extend(
                _parse_table_rows(
                    tier_body,
                    bootstrap_headers,
                    _build_bootstrap_row,
                    file_name=file_name,
                    section_heading=full_heading,
                )
            )

    sec5_heading = "5. Interpretation Rule (L = 20)"

    def _build_interp_row(r: tuple[str, ...]) -> InterpretationRow:
        model_a, model_b = _parse_pair(r[1], file_name=file_name, section_heading=sec5_heading)
        return InterpretationRow(
            tier=clean_cell(r[0]),
            model_a=model_a,
            model_b=model_b,
            mae_class=clean_cell(r[2]),
            mase_class=clean_cell(r[3]),
            label=clean_cell(r[4]),
        )

    interpretation = _parse_table_rows(
        _require_section(sections, sec5_heading, file_name=file_name),
        ["Tier", "Pair (A vs B)", "MAE Class", "MASE Class", "Label"],
        _build_interp_row,
        file_name=file_name,
        section_heading=sec5_heading,
    )

    sec6_heading = "6. Over Time (Calendar-Year Macro-MASE)"
    sec6 = _require_section(sections, sec6_heading, file_name=file_name)
    sec6_subs = split_sections(sec6, level=3, file_name=file_name)
    if not sec6_subs:
        raise ReportFormatError(file_name, sec6_heading, "missing tier subsections")
    over_time_rows: list[OverTimeMaseRow] = []
    for tier_heading, tier_body in sec6_subs.items():
        tier = _parse_tier_label(tier_heading, file_name=file_name, parent_heading=sec6_heading)
        full_heading = f"{sec6_heading} / {tier_heading}"

        def _build_over_time_row(
            r: tuple[str, ...],
            *,
            tier_name: str = tier,
            ctx: str = full_heading,
        ) -> OverTimeMaseRow:
            return OverTimeMaseRow(
                tier=tier_name,
                year=_parse_required_int(
                    r[0], file_name=file_name, section_heading=ctx, field_name="Year"
                ),
                model=clean_cell(r[1]),
                macro_mase=_parse_required_float(
                    r[2], file_name=file_name, section_heading=ctx, field_name="Macro-MASE"
                ),
                n_included=_parse_required_int(
                    r[3], file_name=file_name, section_heading=ctx, field_name="N Included"
                ),
                diff_to_static=_parse_required_float(
                    r[4], file_name=file_name, section_heading=ctx, field_name="Diff to Static"
                ),
            )

        over_time_rows.extend(
            _parse_table_rows(
                tier_body,
                ["Year", "Model", "Macro-MASE", "N Included", "Diff to Static"],
                _build_over_time_row,
                file_name=file_name,
                section_heading=full_heading,
            )
        )

    sec7 = _require_section(sections, "7. MASE-Scale Check", file_name=file_name)
    sec7_subs = split_sections(sec7, level=3, file_name=file_name)

    dist_heading = "Frozen Scale and Scale-to-Volume Distributions"
    mase_scale_distributions = _parse_table_rows(
        _require_section(sec7_subs, dist_heading, file_name=file_name),
        ["Tier", "Statistic", "N Included", "min", "p10", "p25", "p50", "p75", "p90", "max"],
        lambda r: MaseScaleDistributionRow(
            tier=clean_cell(r[0]),
            statistic=clean_cell(r[1]),
            n_included=_parse_required_int(
                r[2], file_name=file_name, section_heading=dist_heading, field_name="N Included"
            ),
            min_val=_parse_required_float(
                r[3], file_name=file_name, section_heading=dist_heading, field_name="min"
            ),
            p10=_parse_required_float(
                r[4], file_name=file_name, section_heading=dist_heading, field_name="p10"
            ),
            p25=_parse_required_float(
                r[5], file_name=file_name, section_heading=dist_heading, field_name="p25"
            ),
            p50=_parse_required_float(
                r[6], file_name=file_name, section_heading=dist_heading, field_name="p50"
            ),
            p75=_parse_required_float(
                r[7], file_name=file_name, section_heading=dist_heading, field_name="p75"
            ),
            p90=_parse_required_float(
                r[8], file_name=file_name, section_heading=dist_heading, field_name="p90"
            ),
            max_val=_parse_required_float(
                r[9], file_name=file_name, section_heading=dist_heading, field_name="max"
            ),
        ),
        file_name=file_name,
        section_heading=dist_heading,
    )

    conc_heading = "Per-Series MASE Concentration (Seed-Averaged)"
    mase_concentration = _parse_table_rows(
        _require_section(sec7_subs, conc_heading, file_name=file_name),
        ["Tier", "Model", "N Included", "Top-3 Share", "Median MASE"],
        lambda r: MaseConcentrationRow(
            tier=clean_cell(r[0]),
            model=clean_cell(r[1]),
            n_included=_parse_required_int(
                r[2], file_name=file_name, section_heading=conc_heading, field_name="N Included"
            ),
            top3_share=_parse_required_float(
                r[3], file_name=file_name, section_heading=conc_heading, field_name="Top-3 Share"
            ),
            median_mase=_parse_required_float(
                r[4], file_name=file_name, section_heading=conc_heading, field_name="Median MASE"
            ),
        ),
        file_name=file_name,
        section_heading=conc_heading,
    )

    wins_heading = "Pairwise MAE Win Counts (MAE-Included Series)"

    def _build_win_row(r: tuple[str, ...]) -> PairwiseWinCountRow:
        model_a, model_b = _parse_pair(r[1], file_name=file_name, section_heading=wins_heading)
        return PairwiseWinCountRow(
            tier=clean_cell(r[0]),
            model_a=model_a,
            model_b=model_b,
            a_lower=_parse_required_int(
                r[2], file_name=file_name, section_heading=wins_heading, field_name="A Lower"
            ),
            b_lower=_parse_required_int(
                r[3], file_name=file_name, section_heading=wins_heading, field_name="B Lower"
            ),
            ties=_parse_required_int(
                r[4], file_name=file_name, section_heading=wins_heading, field_name="Ties"
            ),
        )

    pairwise_win_counts = _parse_table_rows(
        _require_section(sec7_subs, wins_heading, file_name=file_name),
        ["Tier", "Pair (A vs B)", "A Lower", "B Lower", "Ties"],
        _build_win_row,
        file_name=file_name,
        section_heading=wins_heading,
    )

    sec8 = _require_section(sections, "8. Lower-Volume Hypothesis", file_name=file_name)
    sec8_subs = split_sections(sec8, level=3, file_name=file_name)

    spear_heading = "Spearman Correlation (Volume vs log(MAE_A / MAE_B))"

    def _build_spearman_row(r: tuple[str, ...]) -> LowerVolumeSpearmanRow:
        model_a, model_b = _parse_pair(r[1], file_name=file_name, section_heading=spear_heading)
        nan_l20, nan_l5, nan_l60 = _parse_nan_samples_triple(
            r[8], file_name=file_name, section_heading=spear_heading
        )
        return LowerVolumeSpearmanRow(
            role=clean_cell(r[0]),
            model_a=model_a,
            model_b=model_b,
            rho_point=_parse_required_float(
                r[2], file_name=file_name, section_heading=spear_heading, field_name="Rho Point"
            ),
            n_used=_parse_required_int(
                r[3], file_name=file_name, section_heading=spear_heading, field_name="N Used"
            ),
            n_dropped=_parse_required_int(
                r[4], file_name=file_name, section_heading=spear_heading, field_name="N Dropped"
            ),
            ci_l20=_parse_required_ci(
                r[5], file_name=file_name, section_heading=spear_heading, field_name="95% CI (L=20)"
            ),
            ci_l5=_parse_required_ci(
                r[6], file_name=file_name, section_heading=spear_heading, field_name="95% CI (L=5)"
            ),
            ci_l60=_parse_required_ci(
                r[7], file_name=file_name, section_heading=spear_heading, field_name="95% CI (L=60)"
            ),
            nan_samples_l20=nan_l20,
            nan_samples_l5=nan_l5,
            nan_samples_l60=nan_l60,
            verdict=clean_cell(r[9]),
        )

    lower_volume_spearman = _parse_table_rows(
        _require_section(sec8_subs, spear_heading, file_name=file_name),
        [
            "Role",
            "Pair (A vs B)",
            "Rho Point",
            "N Used",
            "N Dropped",
            "95% CI (L=20)",
            "95% CI (L=5)",
            "95% CI (L=60)",
            "NaN Samples (L=20/5/60)",
            "Verdict",
        ],
        _build_spearman_row,
        file_name=file_name,
        section_heading=spear_heading,
    )

    med_heading = "Median r_s per Formal Tier (Primary Pair)"

    def _build_tier_median_row(r: tuple[str, ...]) -> LowerVolumeTierMedianRow:
        model_a, model_b = _parse_pair(r[1], file_name=file_name, section_heading=med_heading)
        return LowerVolumeTierMedianRow(
            tier=clean_cell(r[0]),
            model_a=model_a,
            model_b=model_b,
            median_r_s=_parse_required_float(
                r[2], file_name=file_name, section_heading=med_heading, field_name="Median r_s"
            ),
            n_valid=_parse_required_int(
                r[3], file_name=file_name, section_heading=med_heading, field_name="N Valid"
            ),
        )

    lower_volume_tier_medians = _parse_table_rows(
        _require_section(sec8_subs, med_heading, file_name=file_name),
        ["Tier", "Pair (A vs B)", "Median r_s", "N Valid"],
        _build_tier_median_row,
        file_name=file_name,
        section_heading=med_heading,
    )

    return ForecastAnalysisReport(
        source_path=source_path,
        provenance=provenance,
        run_ids=run_ids,
        gate_per_run=gate_per_run,
        gate_seed_average=gate_seed_average,
        headline=headline,
        bootstrap=tuple(bootstrap_rows),
        interpretation=interpretation,
        over_time=tuple(over_time_rows),
        mase_scale_distributions=mase_scale_distributions,
        mase_concentration=mase_concentration,
        pairwise_win_counts=pairwise_win_counts,
        lower_volume_spearman=lower_volume_spearman,
        lower_volume_tier_medians=lower_volume_tier_medians,
    )


def load_forecast_analysis(path: str | Path) -> ForecastAnalysisReport:
    """Load and parse docs/results/forecast_analysis.md."""
    resolved = Path(path)
    return parse_forecast_analysis(read_text(resolved), source_path=resolved)


# ---------------------------------------------------------------------------
# Natural-drift screening loader
# ---------------------------------------------------------------------------


def _parse_screening_provenance(body: str, *, file_name: str) -> ScreeningProvenance:
    heading = "2. Provenance"
    command = _require_regex(
        r"^-\s+Command:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Command",
    ).group(1)
    git_commit = _require_regex(
        r"^-\s+Git commit SHA:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Git commit SHA",
    ).group(1)
    git_clean = _parse_bool_tf(
        _require_regex(
            r"^-\s+Git clean:\s*`(True|False)`",
            body,
            file_name=file_name,
            section_heading=heading,
            field_name="Git clean",
        ).group(1),
        file_name=file_name,
        section_heading=heading,
        field_name="Git clean",
    )
    series_sha = _require_regex(
        r"^-\s+`series\.parquet` SHA-256:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series.parquet SHA-256",
    ).group(1)
    series_meta_sha = _require_regex(
        r"^-\s+`series_meta\.parquet` SHA-256:\s*`([0-9a-fA-F]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="series_meta.parquet SHA-256",
    ).group(1)
    python_version = _require_regex(
        r"^-\s+Python:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="Python",
    ).group(1)
    numpy_version = _require_regex(
        r"^-\s+NumPy:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="NumPy",
    ).group(1)
    pandas_version = _require_regex(
        r"^-\s+pandas:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="pandas",
    ).group(1)
    ruptures_version = _require_regex(
        r"^-\s+ruptures:\s*`([^`]+)`",
        body,
        file_name=file_name,
        section_heading=heading,
        field_name="ruptures",
    ).group(1)

    return ScreeningProvenance(
        command=command,
        git_commit=git_commit,
        git_clean=git_clean,
        series_sha256=series_sha,
        series_meta_sha256=series_meta_sha,
        python_version=python_version,
        numpy_version=numpy_version,
        pandas_version=pandas_version,
        ruptures_version=ruptures_version,
    )


def _parse_screening_parameters(body: str, *, file_name: str) -> ScreeningParameters:
    heading = "3. Parameters"
    raw_map: dict[str, str] = {}
    for line in normalize_newlines(body).split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^-\s+`([^`]+)`:\s*(.+?)\s*$", stripped)
        if match is None:
            raise ReportFormatError(
                file_name, heading, f"unexpected parameter bullet format: {stripped!r}"
            )
        raw_map[match.group(1)] = match.group(2)

    def _param_int(key: str) -> int:
        if key not in raw_map:
            raise ReportFormatError(file_name, heading, f"missing parameter {key!r}")
        return _parse_required_int(
            raw_map[key], file_name=file_name, section_heading=heading, field_name=key
        )

    def _param_float(key: str) -> float:
        if key not in raw_map:
            raise ReportFormatError(file_name, heading, f"missing parameter {key!r}")
        return _parse_required_float(
            raw_map[key], file_name=file_name, section_heading=heading, field_name=key
        )

    if "D030_PELT_MODEL" not in raw_map:
        raise ReportFormatError(file_name, heading, "missing parameter 'D030_PELT_MODEL'")
    if "D030_RECURRENCE_MULTIPLES" not in raw_map:
        raise ReportFormatError(file_name, heading, "missing parameter 'D030_RECURRENCE_MULTIPLES'")

    return ScreeningParameters(
        first_screened_tick=_param_int("first_screened_tick"),
        last_tick=_param_int("D030_LAST_TICK"),
        block_length=_param_int("D030_BLOCK_LENGTH"),
        n_blocks=_param_int("D030_N_BLOCKS"),
        pelt_model=clean_cell(raw_map["D030_PELT_MODEL"]),
        pelt_min_size=_param_int("D030_PELT_MIN_SIZE"),
        pelt_jump=_param_int("D030_PELT_JUMP"),
        penalty_constant=_param_float("D030_PENALTY_CONSTANT"),
        mad_scale=_param_float("D030_MAD_SCALE"),
        effect_floor=_param_float("D030_EFFECT_FLOOR"),
        strong_floor=_param_float("D030_STRONG_FLOOR"),
        strong_sigma_multiple=_param_float("D030_STRONG_SIGMA_MULTIPLE"),
        recurrence_period=_param_int("D030_RECURRENCE_PERIOD"),
        recurrence_tolerance=_param_int("D030_RECURRENCE_TOLERANCE"),
        recurrence_multiples=_parse_int_tuple(
            raw_map["D030_RECURRENCE_MULTIPLES"],
            file_name=file_name,
            section_heading=heading,
            field_name="D030_RECURRENCE_MULTIPLES",
        ),
    )


def _parse_date_range(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
) -> tuple[date, date]:
    cleaned = clean_cell(raw)
    parts = cleaned.split("..")
    if len(parts) != 2:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"expected 'YYYY-MM-DD..YYYY-MM-DD' date range, got {raw!r}",
        )
    start = _parse_date_iso(
        parts[0], file_name=file_name, section_heading=section_heading, field_name="date_start"
    )
    end = _parse_date_iso(
        parts[1], file_name=file_name, section_heading=section_heading, field_name="date_end"
    )
    if start > end:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"date_start exceeds date_end in {raw!r}",
        )
    return start, end


def _parse_direction(
    raw: str,
    *,
    file_name: str,
    section_heading: str,
) -> int:
    val = _parse_required_int(
        raw, file_name=file_name, section_heading=section_heading, field_name="Direction"
    )
    if val not in (-1, 1):
        raise ReportFormatError(
            file_name,
            section_heading,
            f"Direction must be -1 or +1, got {raw!r}",
        )
    return val


def parse_natural_drift_screening(
    text: str,
    *,
    source_path: Path,
) -> NaturalDriftScreeningReport:
    """Parse natural-drift screening markdown text into typed frozen dataclasses."""
    file_name = source_path.name
    sections = split_sections(text, level=2, file_name=file_name)

    prov_body = _require_section(sections, "2. Provenance", file_name=file_name)
    provenance = _parse_screening_provenance(prov_body, file_name=file_name)

    params_body = _require_section(sections, "3. Parameters", file_name=file_name)
    parameters = _parse_screening_parameters(params_body, file_name=file_name)

    sec4_heading = "4. Data Accounting"
    sec4 = _require_section(sections, sec4_heading, file_name=file_name)
    accounting = _parse_table_rows(
        _body_before_subsections(sec4),
        [
            "Tier",
            "Total",
            "Screened (Non-Degenerate)",
            "Screened (With CP)",
            "Screened (No CP)",
            "Degenerate",
            "Introduction",
            "Insufficient History",
        ],
        lambda r: ScreeningAccountingRow(
            tier=clean_cell(r[0]),
            total=_parse_required_int(
                r[1], file_name=file_name, section_heading=sec4_heading, field_name="Total"
            ),
            screened_non_degenerate=_parse_required_int(
                r[2],
                file_name=file_name,
                section_heading=sec4_heading,
                field_name="Screened (Non-Degenerate)",
            ),
            screened_with_cp=_parse_required_int(
                r[3],
                file_name=file_name,
                section_heading=sec4_heading,
                field_name="Screened (With CP)",
            ),
            screened_no_cp=_parse_required_int(
                r[4],
                file_name=file_name,
                section_heading=sec4_heading,
                field_name="Screened (No CP)",
            ),
            degenerate=_parse_required_int(
                r[5], file_name=file_name, section_heading=sec4_heading, field_name="Degenerate"
            ),
            introduction=_parse_required_int(
                r[6],
                file_name=file_name,
                section_heading=sec4_heading,
                field_name="Introduction",
            ),
            insufficient_history=_parse_required_int(
                r[7],
                file_name=file_name,
                section_heading=sec4_heading,
                field_name="Insufficient History",
            ),
        ),
        file_name=file_name,
        section_heading=sec4_heading,
    )

    sec4_subs = split_sections(sec4, level=3, file_name=file_name)
    not_screened_heading = "Not Screened Series"
    not_screened_series = _parse_table_rows(
        _require_section(sec4_subs, not_screened_heading, file_name=file_name),
        [
            "Series",
            "Tier",
            "First Record Date",
            "Observations Before First Screened Tick",
            "Reason",
        ],
        lambda r: NotScreenedSeriesRow(
            series=clean_cell(r[0]),
            tier=clean_cell(r[1]),
            first_record_date=_parse_date_iso(
                r[2],
                file_name=file_name,
                section_heading=not_screened_heading,
                field_name="First Record Date",
            ),
            observations_before_first_screened_tick=_parse_required_int(
                r[3],
                file_name=file_name,
                section_heading=not_screened_heading,
                field_name="Observations Before First Screened Tick",
            ),
            reason=clean_cell(r[4]),
        ),
        file_name=file_name,
        section_heading=not_screened_heading,
    )

    sec5_heading = "5. Outcome"
    sec5 = _require_section(sections, sec5_heading, file_name=file_name)
    outcome = _parse_table_rows(
        sec5,
        ["Tier", "N_qual", "N_strong"],
        lambda r: ScreeningOutcomeRow(
            tier=clean_cell(r[0]),
            n_qual=_parse_required_int(
                r[1], file_name=file_name, section_heading=sec5_heading, field_name="N_qual"
            ),
            n_strong=_parse_required_int(
                r[2], file_name=file_name, section_heading=sec5_heading, field_name="N_strong"
            ),
        ),
        file_name=file_name,
        section_heading=sec5_heading,
    )
    outcome_statement = _require_regex(
        r"^(N_qual\s*=.*)$",
        sec5,
        file_name=file_name,
        section_heading=sec5_heading,
        field_name="outcome_statement",
    ).group(1)

    sec6_heading = "6. Change Points"

    def _build_cp_row(r: tuple[str, ...]) -> ChangePointRow:
        date_start, date_end = _parse_date_range(
            r[4], file_name=file_name, section_heading=sec6_heading
        )
        return ChangePointRow(
            series=clean_cell(r[0]),
            tier=clean_cell(r[1]),
            block=_parse_required_int(
                r[2], file_name=file_name, section_heading=sec6_heading, field_name="Block"
            ),
            tick=_parse_required_int(
                r[3], file_name=file_name, section_heading=sec6_heading, field_name="Tick"
            ),
            date_start=date_start,
            date_end=date_end,
            direction=_parse_direction(r[5], file_name=file_name, section_heading=sec6_heading),
            delta=_parse_required_float(
                r[6], file_name=file_name, section_heading=sec6_heading, field_name="Delta"
            ),
            sigma_hat=_parse_required_float(
                r[7], file_name=file_name, section_heading=sec6_heading, field_name="Sigma Hat"
            ),
            qualifying=_parse_bool_tf(
                r[8], file_name=file_name, section_heading=sec6_heading, field_name="Qualifying"
            ),
            strong=_parse_bool_tf(
                r[9], file_name=file_name, section_heading=sec6_heading, field_name="Strong"
            ),
            recurrent=_parse_bool_tf(
                r[10], file_name=file_name, section_heading=sec6_heading, field_name="Recurrent"
            ),
        )

    change_points = _parse_table_rows(
        _require_section(sections, sec6_heading, file_name=file_name),
        [
            "Series",
            "Tier",
            "Block",
            "Tick",
            "Date Range",
            "Direction",
            "Delta",
            "Sigma Hat",
            "Qualifying",
            "Strong",
            "Recurrent",
        ],
        _build_cp_row,
        file_name=file_name,
        section_heading=sec6_heading,
    )

    sec7_heading = "7. Natural Drift Segments"
    segments = _parse_table_rows(
        _require_section(sections, sec7_heading, file_name=file_name),
        ["Series", "Tier", "Start Tick", "End Tick", "Length", "Direction", "Strong"],
        lambda r: NaturalDriftSegmentRow(
            series=clean_cell(r[0]),
            tier=clean_cell(r[1]),
            start_tick=_parse_required_int(
                r[2], file_name=file_name, section_heading=sec7_heading, field_name="Start Tick"
            ),
            end_tick=_parse_required_int(
                r[3], file_name=file_name, section_heading=sec7_heading, field_name="End Tick"
            ),
            length=_parse_required_int(
                r[4], file_name=file_name, section_heading=sec7_heading, field_name="Length"
            ),
            direction=_parse_direction(r[5], file_name=file_name, section_heading=sec7_heading),
            strong=_parse_bool_tf(
                r[6], file_name=file_name, section_heading=sec7_heading, field_name="Strong"
            ),
        ),
        file_name=file_name,
        section_heading=sec7_heading,
    )

    sec8_heading = "8. Screened Series With No Change Point"
    sec8_body = _require_section(sections, sec8_heading, file_name=file_name)
    no_cp_series: list[str] = []
    for line in normalize_newlines(sec8_body).split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("- "):
            raise ReportFormatError(
                file_name,
                sec8_heading,
                f"expected bullet line '- <series>', got {stripped!r}",
            )
        series_name = stripped[2:].strip()
        if not series_name:
            raise ReportFormatError(file_name, sec8_heading, "empty series name in bullet list")
        no_cp_series.append(series_name)
    if not no_cp_series:
        raise ReportFormatError(file_name, sec8_heading, "no series listed")

    sec9_heading = "9. Return Days"
    sec9_body = _require_section(sections, sec9_heading, file_name=file_name)
    all_match = _require_regex(
        r"^-\s+All series in screened window \((\d+)\.\.(\d+)\):\s*(\d+)",
        sec9_body,
        file_name=file_name,
        section_heading=sec9_heading,
        field_name="All series return days",
    )
    elig_match = _require_regex(
        r"^-\s+Eligible series in screened window \((\d+)\.\.(\d+)\):\s*(\d+)",
        sec9_body,
        file_name=file_name,
        section_heading=sec9_heading,
        field_name="Eligible series return days",
    )
    win_start = _parse_required_int(
        all_match.group(1),
        file_name=file_name,
        section_heading=sec9_heading,
        field_name="window_start_tick",
    )
    win_end = _parse_required_int(
        all_match.group(2),
        file_name=file_name,
        section_heading=sec9_heading,
        field_name="window_end_tick",
    )
    if (
        _parse_required_int(
            elig_match.group(1),
            file_name=file_name,
            section_heading=sec9_heading,
            field_name="elig_window_start_tick",
        )
        != win_start
        or _parse_required_int(
            elig_match.group(2),
            file_name=file_name,
            section_heading=sec9_heading,
            field_name="elig_window_end_tick",
        )
        != win_end
    ):
        raise ReportFormatError(
            file_name, sec9_heading, "mismatched screened window bounds in return days"
        )
    return_days = ReturnDaysSummary(
        window_start_tick=win_start,
        window_end_tick=win_end,
        all_series=_parse_required_int(
            all_match.group(3),
            file_name=file_name,
            section_heading=sec9_heading,
            field_name="all_series",
        ),
        eligible_series=_parse_required_int(
            elig_match.group(3),
            file_name=file_name,
            section_heading=sec9_heading,
            field_name="eligible_series",
        ),
    )

    sec10_heading = "10. Synthetic Calibration"
    calibration = _parse_table_rows(
        _require_section(sections, sec10_heading, file_name=file_name),
        ["Row", "Measured (%)", "D-030 (%)", "Coach Reference (%)"],
        lambda r: CalibrationRow(
            row=clean_cell(r[0]),
            measured_pct=_parse_required_float(
                r[1], file_name=file_name, section_heading=sec10_heading, field_name="Measured (%)"
            ),
            d030_pct=_parse_required_float(
                r[2], file_name=file_name, section_heading=sec10_heading, field_name="D-030 (%)"
            ),
            coach_reference_pct=_parse_required_float(
                r[3],
                file_name=file_name,
                section_heading=sec10_heading,
                field_name="Coach Reference (%)",
            ),
        ),
        file_name=file_name,
        section_heading=sec10_heading,
    )

    sec11_heading = "11. Limitations"
    sec11_body = _require_section(sections, sec11_heading, file_name=file_name)
    limitations: list[ScreeningLimitation] = []
    for line in normalize_newlines(sec11_body).split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^-\s+([^:]+):\s*(.+)$", stripped)
        if match is None:
            raise ReportFormatError(
                file_name,
                sec11_heading,
                f"expected '- <topic>: <detail>', got {stripped!r}",
            )
        limitations.append(
            ScreeningLimitation(topic=match.group(1).strip(), detail=match.group(2).strip())
        )
    if not limitations:
        raise ReportFormatError(file_name, sec11_heading, "no limitations listed")

    return NaturalDriftScreeningReport(
        source_path=source_path,
        provenance=provenance,
        parameters=parameters,
        accounting=accounting,
        not_screened_series=not_screened_series,
        outcome=outcome,
        outcome_statement=outcome_statement,
        change_points=change_points,
        segments=segments,
        series_without_cp=tuple(no_cp_series),
        return_days=return_days,
        calibration=calibration,
        limitations=tuple(limitations),
    )


def load_natural_drift_screening(path: str | Path) -> NaturalDriftScreeningReport:
    """Load and parse docs/results/natural_drift_screening.md."""
    resolved = Path(path)
    return parse_natural_drift_screening(read_text(resolved), source_path=resolved)
