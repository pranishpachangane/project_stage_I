"""Tests for live cross-document and local-parquet integrity checks."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from driftcl.dashboard.evidence import (
    load_baseline_benchmark,
    load_forecast_analysis,
    load_natural_drift_screening,
)
from driftcl.dashboard.integrity import (
    check_bootstrap_distinguishability,
    check_core_macro_mase_match,
    check_data_hashes_across_reports,
    check_interpretation_rule,
    check_local_parquet_hashes,
    check_run_ids_match,
    check_screening_outcome_counts,
    check_segment_lengths,
    run_all_integrity_checks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "docs" / "results" / "baseline_benchmark.md"
FORECAST_PATH = REPO_ROOT / "docs" / "results" / "forecast_analysis.md"
SCREENING_PATH = REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"


def test_all_report_integrity_checks_pass_on_real_reports(tmp_path: Path) -> None:
    baseline = load_baseline_benchmark(BASELINE_PATH)
    forecast = load_forecast_analysis(FORECAST_PATH)
    screening = load_natural_drift_screening(SCREENING_PATH)

    checks = run_all_integrity_checks(
        baseline,
        forecast,
        screening,
        processed_dir=tmp_path / "missing_processed",
    )
    assert len(checks) == 8
    for chk in checks[:7]:
        assert chk.passed is True, f"{chk.name} failed unexpectedly: {chk.detail}"

    local_chk = checks[7]
    assert local_chk.passed is None
    assert "not checked: files not present" in local_chk.a_value


def test_corrupted_in_memory_copies_fail_each_check() -> None:
    baseline = load_baseline_benchmark(BASELINE_PATH)
    forecast = load_forecast_analysis(FORECAST_PATH)
    screening = load_natural_drift_screening(SCREENING_PATH)

    # 1. Corrupt one run ID.
    bad_runs = (replace(baseline.runs[0], run_id="deadbeef" * 4), *baseline.runs[1:])
    assert check_run_ids_match(replace(baseline, runs=bad_runs), forecast).passed is False

    # 2. Corrupt one core macro-MASE value.
    bad_mase_rows = (
        replace(
            baseline.per_tier_macro_mase[0],
            core=replace(baseline.per_tier_macro_mase[0].core, mean=9.9999),
        ),
        *baseline.per_tier_macro_mase[1:],
    )
    assert (
        check_core_macro_mase_match(
            replace(baseline, per_tier_macro_mase=bad_mase_rows), forecast
        ).passed
        is False
    )

    # 3. Corrupt one data hash.
    bad_prov = replace(forecast.provenance, series_sha256="0" * 64)
    assert (
        check_data_hashes_across_reports(
            baseline, replace(forecast, provenance=bad_prov), screening
        ).passed
        is False
    )

    # 4. Corrupt one screening outcome count.
    bad_outcome = (replace(screening.outcome[0], n_qual=999), *screening.outcome[1:])
    assert check_screening_outcome_counts(replace(screening, outcome=bad_outcome)).passed is False

    # 5. Corrupt one bootstrap distinguishability label.
    bad_boot = (
        replace(forecast.bootstrap[0], label="not distinguishable"),
        *forecast.bootstrap[1:],
    )
    assert check_bootstrap_distinguishability(replace(forecast, bootstrap=bad_boot)).passed is False

    # 6. Corrupt one interpretation label.
    bad_interp = (
        replace(forecast.interpretation[0], label="metric-dependent"),
        *forecast.interpretation[1:],
    )
    assert check_interpretation_rule(replace(forecast, interpretation=bad_interp)).passed is False

    # 7. Corrupt one segment length.
    bad_segments = (
        replace(screening.segments[0], length=screening.segments[0].length + 1),
        *screening.segments[1:],
    )
    assert check_segment_lengths(replace(screening, segments=bad_segments)).passed is False


def test_local_parquet_hash_check_match_and_mismatch(tmp_path: Path) -> None:
    baseline = load_baseline_benchmark(BASELINE_PATH)
    series_bytes = b"synthetic series bytes"
    meta_bytes = b"synthetic meta bytes"
    (tmp_path / "series.parquet").write_bytes(series_bytes)
    (tmp_path / "series_meta.parquet").write_bytes(meta_bytes)

    series_sha = hashlib.sha256(series_bytes).hexdigest().upper()
    meta_sha = hashlib.sha256(meta_bytes).hexdigest().upper()

    matching_prov = replace(
        baseline.provenance,
        series_sha256=series_sha.lower(),
        series_meta_sha256=meta_sha.lower(),
    )
    assert (
        check_local_parquet_hashes(replace(baseline, provenance=matching_prov), tmp_path).passed
        is True
    )

    mismatch_prov = replace(baseline.provenance, series_sha256="F" * 64)
    assert (
        check_local_parquet_hashes(replace(baseline, provenance=mismatch_prov), tmp_path).passed
        is False
    )
