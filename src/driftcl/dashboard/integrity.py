"""Pure cross-document and local-parquet integrity checks for Stage I reports."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from driftcl.dashboard.evidence import (
    BaselineBenchmarkReport,
    ForecastAnalysisReport,
    NaturalDriftScreeningReport,
)

_EXPECTED_TIERS: tuple[str, ...] = ("core", "extended", "sparse")


@dataclass(frozen=True)
class IntegrityCheck:
    """Result of one live cross-document or local-data integrity check."""

    name: str
    a_value: str
    b_value: str
    passed: bool | None
    detail: str


def _classify_interval_sign(interval: tuple[float, float]) -> str:
    lo, hi = interval
    if lo > 0.0:
        return "positive"
    if hi < 0.0:
        return "negative"
    return "includes_zero"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def check_run_ids_match(
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
) -> IntegrityCheck:
    """Check 1: 22 run IDs in baseline_benchmark.md equal the 22 run IDs in forecast_analysis.md."""
    set_a = {(row.model, row.seed, row.run_id) for row in baseline.runs}
    set_b = {(row.model, row.seed, row.run_id) for row in forecast.run_ids}
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    passed = len(baseline.runs) == 22 and len(forecast.run_ids) == 22 and not only_a and not only_b
    detail = (
        "All 22 (model, seed, run_id) tuples match."
        if passed
        else f"Mismatch: baseline-only={only_a}, forecast-only={only_b}"
    )
    return IntegrityCheck(
        name="1. Evaluation Run IDs match (baseline vs forecast analysis)",
        a_value=f"{len(baseline.runs)} runs ({len(set_a)} unique)",
        b_value=f"{len(forecast.run_ids)} runs ({len(set_b)} unique)",
        passed=passed,
        detail=detail,
    )


def check_core_macro_mase_match(
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
) -> IntegrityCheck:
    """Check 2: Core macro-MASE (4 dp) matches across baseline per-tier and forecast headline."""
    map_a = {row.model: f"{row.core.mean:.4f}" for row in baseline.per_tier_macro_mase}
    map_b = {row.model: f"{row.macro_mase:.4f}" for row in forecast.headline if row.tier == "core"}
    models = sorted(set(map_a) | set(map_b))
    mismatches = [
        f"{m}: {map_a.get(m, 'missing')} != {map_b.get(m, 'missing')}"
        for m in models
        if map_a.get(m) != map_b.get(m)
    ]
    passed = len(map_a) == 6 and len(map_b) == 6 and not mismatches
    detail = "All 6 models match at 4 dp." if passed else f"Mismatches: {'; '.join(mismatches)}"
    return IntegrityCheck(
        name="2. Core Macro-MASE (4 dp) match for all 6 models",
        a_value=", ".join(f"{m}={v}" for m, v in map_a.items()),
        b_value=", ".join(f"{m}={v}" for m, v in map_b.items()),
        passed=passed,
        detail=detail,
    )


def check_data_hashes_across_reports(
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
    screening: NaturalDriftScreeningReport,
) -> IntegrityCheck:
    """Check 3: series.parquet and series_meta.parquet SHA-256 agree across all 3 reports."""
    series_hashes = {
        "baseline": baseline.provenance.series_sha256.upper(),
        "forecast": forecast.provenance.series_sha256.upper(),
        "screening": screening.provenance.series_sha256.upper(),
    }
    meta_hashes = {
        "baseline": baseline.provenance.series_meta_sha256.upper(),
        "forecast": forecast.provenance.series_meta_sha256.upper(),
        "screening": screening.provenance.series_meta_sha256.upper(),
    }
    series_unique = set(series_hashes.values())
    meta_unique = set(meta_hashes.values())
    passed = len(series_unique) == 1 and len(meta_unique) == 1
    a_val = f"series={series_hashes['baseline'][:12]}..., meta={meta_hashes['baseline'][:12]}..."
    b_val = (
        f"forecast=({series_hashes['forecast'][:12]}..., {meta_hashes['forecast'][:12]}...); "
        f"screening=({series_hashes['screening'][:12]}..., {meta_hashes['screening'][:12]}...)"
    )
    detail = (
        f"All 3 reports agree on series={next(iter(series_unique))} "
        f"and series_meta={next(iter(meta_unique))}."
        if passed
        else f"Hash mismatch: series={series_hashes}, meta={meta_hashes}"
    )
    return IntegrityCheck(
        name="3. Processed parquet SHA-256 match across all 3 reports",
        a_value=a_val,
        b_value=b_val,
        passed=passed,
        detail=detail,
    )


def check_screening_outcome_counts(
    screening: NaturalDriftScreeningReport,
) -> IntegrityCheck:
    """Check 4: Outcome table (N_qual, N_strong) matches recomputation from 83 change points."""
    reported = {row.tier: (row.n_qual, row.n_strong) for row in screening.outcome}
    recomputed: dict[str, tuple[int, int]] = {}
    for tier in _EXPECTED_TIERS:
        events = [
            cp
            for cp in screening.change_points
            if cp.tier == tier and cp.qualifying and not cp.recurrent
        ]
        recomputed[tier] = (len(events), sum(1 for cp in events if cp.strong))
    all_events = [cp for cp in screening.change_points if cp.qualifying and not cp.recurrent]
    recomputed["all"] = (len(all_events), sum(1 for cp in all_events if cp.strong))

    passed = len(screening.change_points) == 83 and reported == recomputed
    a_val = ", ".join(f"{t}={v[0]}/{v[1]}" for t, v in reported.items())
    b_val = ", ".join(f"{t}={v[0]}/{v[1]}" for t, v in recomputed.items())
    detail = (
        "Reported N_qual/N_strong matches qualifying & non-recurrent counts from 83 CPs."
        if passed
        else (
            f"Mismatch (n_cp={len(screening.change_points)}): "
            f"reported={reported}, recomputed={recomputed}"
        )
    )
    return IntegrityCheck(
        name="4. Screening outcome (N_qual/N_strong) vs 83 change points",
        a_value=a_val,
        b_value=b_val,
        passed=passed,
        detail=detail,
    )


def check_bootstrap_distinguishability(
    forecast: ForecastAnalysisReport,
) -> IntegrityCheck:
    """Check 5: Section 4 labels match the 3-block-length CI exclusion rule across 36 rows."""
    mismatches: list[str] = []
    for row in forecast.bootstrap:
        signs = [
            _classify_interval_sign(row.ci_l20),
            _classify_interval_sign(row.ci_l5),
            _classify_interval_sign(row.ci_l60),
        ]
        if all(s == "positive" for s in signs) or all(s == "negative" for s in signs):
            expected = "distinguishable"
        elif all(s in ("positive", "negative") for s in signs):
            expected = "not distinguishable (sign flips across L)"
        else:
            expected = "not distinguishable"

        if row.label != expected:
            mismatches.append(
                f"{row.metric}/{row.tier}/{row.pair}: got {row.label!r}, expected {expected!r}"
            )

    passed = len(forecast.bootstrap) == 36 and not mismatches
    n_dist = sum(1 for row in forecast.bootstrap if row.label == "distinguishable")
    detail = (
        f"All {len(forecast.bootstrap)} rows match rule ({n_dist} distinguishable)."
        if passed
        else f"Mismatches ({len(mismatches)}): {'; '.join(mismatches[:5])}"
    )
    return IntegrityCheck(
        name="5. Bootstrap distinguishability rule (36 rows, L=20/5/60)",
        a_value=f"{len(forecast.bootstrap)} reported rows",
        b_value=f"{len(forecast.bootstrap) - len(mismatches)} rule matches",
        passed=passed,
        detail=detail,
    )


def check_interpretation_rule(
    forecast: ForecastAnalysisReport,
) -> IntegrityCheck:
    """Check 6: Section 5 interpretation rows match L=20 MAE & MASE CIs (18 rows)."""
    l20_lookup = {
        (row.metric, row.tier, row.model_a, row.model_b): row.ci_l20 for row in forecast.bootstrap
    }
    mismatches: list[str] = []
    for row in forecast.interpretation:
        mae_ci = l20_lookup.get(("macro_mae", row.tier, row.model_a, row.model_b))
        mase_ci = l20_lookup.get(("macro_mase", row.tier, row.model_a, row.model_b))
        if mae_ci is None or mase_ci is None:
            mismatches.append(f"{row.tier}/{row.pair}: missing bootstrap L=20 CI")
            continue
        expected_mae = _classify_interval_sign(mae_ci)
        expected_mase = _classify_interval_sign(mase_ci)
        expected_label = "interpretable" if expected_mae == expected_mase else "metric-dependent"
        if (row.mae_class, row.mase_class, row.label) != (
            expected_mae,
            expected_mase,
            expected_label,
        ):
            mismatches.append(
                f"{row.tier}/{row.pair}: got {(row.mae_class, row.mase_class, row.label)}, "
                f"expected {(expected_mae, expected_mase, expected_label)}"
            )

    passed = len(forecast.interpretation) == 18 and not mismatches
    detail = (
        f"All {len(forecast.interpretation)} interpretation rows match L=20 CIs."
        if passed
        else f"Mismatches ({len(mismatches)}): {'; '.join(mismatches[:5])}"
    )
    return IntegrityCheck(
        name="6. Interpretation rule (18 rows, L=20 MAE vs MASE)",
        a_value=f"{len(forecast.interpretation)} reported rows",
        b_value=f"{len(forecast.interpretation) - len(mismatches)} rule matches",
        passed=passed,
        detail=detail,
    )


def check_segment_lengths(
    screening: NaturalDriftScreeningReport,
) -> IntegrityCheck:
    """Check 7: Segment length == end_tick - start_tick + 1 across all 53 segments."""
    mismatches = [
        f"{seg.series}@{seg.start_tick}: len={seg.length} vs {seg.end_tick - seg.start_tick + 1}"
        for seg in screening.segments
        if seg.length != seg.end_tick - seg.start_tick + 1
    ]
    passed = len(screening.segments) == 53 and not mismatches
    detail = (
        f"All {len(screening.segments)} segments satisfy length == end_tick - start_tick + 1."
        if passed
        else f"Mismatches: {'; '.join(mismatches[:5])}"
    )
    return IntegrityCheck(
        name="7. Screening segment length == end_tick - start_tick + 1 (53 rows)",
        a_value=f"{len(screening.segments)} reported segments",
        b_value=f"{len(screening.segments) - len(mismatches)} arithmetic matches",
        passed=passed,
        detail=detail,
    )


def check_local_parquet_hashes(
    baseline: BaselineBenchmarkReport,
    processed_dir: Path,
) -> IntegrityCheck:
    """Check 8: Local data/processed/*.parquet SHA-256 vs report hashes, or not-checked."""
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"
    pinned_series = baseline.provenance.series_sha256.upper()
    pinned_meta = baseline.provenance.series_meta_sha256.upper()
    pinned_summary = f"series={pinned_series[:12]}..., meta={pinned_meta[:12]}..."

    if not (series_path.is_file() and meta_path.is_file()):
        missing = [p.name for p in (series_path, meta_path) if not p.is_file()]
        return IntegrityCheck(
            name="8. Local data/processed/*.parquet SHA-256 vs pinned hashes",
            a_value="not checked: files not present",
            b_value=pinned_summary,
            passed=None,
            detail=f"not checked: files not present ({', '.join(missing)})",
        )

    local_series = _sha256_file(series_path)
    local_meta = _sha256_file(meta_path)
    passed = local_series == pinned_series and local_meta == pinned_meta
    local_summary = f"series={local_series[:12]}..., meta={local_meta[:12]}..."
    detail = (
        "Local series.parquet and series_meta.parquet match pinned SHA-256 digests."
        if passed
        else (
            f"Mismatch: local=({local_series}, {local_meta}), "
            f"pinned=({pinned_series}, {pinned_meta})"
        )
    )
    return IntegrityCheck(
        name="8. Local data/processed/*.parquet SHA-256 vs pinned hashes",
        a_value=local_summary,
        b_value=pinned_summary,
        passed=passed,
        detail=detail,
    )


def run_all_integrity_checks(
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
    screening: NaturalDriftScreeningReport,
    *,
    processed_dir: Path | None = None,
) -> tuple[IntegrityCheck, ...]:
    """Run all 8 integrity checks and return their frozen results."""
    target_dir = processed_dir if processed_dir is not None else Path("data/processed")
    return (
        check_run_ids_match(baseline, forecast),
        check_core_macro_mase_match(baseline, forecast),
        check_data_hashes_across_reports(baseline, forecast, screening),
        check_screening_outcome_counts(screening),
        check_bootstrap_distinguishability(forecast),
        check_interpretation_rule(forecast),
        check_segment_lengths(screening),
        check_local_parquet_hashes(baseline, target_dir),
    )
