"""Tests for evidence loaders against committed Stage I reports and mutations."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import pytest

from driftcl.dashboard.evidence import (
    load_baseline_benchmark,
    load_forecast_analysis,
    load_natural_drift_screening,
    parse_baseline_benchmark,
    parse_forecast_analysis,
    parse_natural_drift_screening,
)
from driftcl.dashboard.md_tables import ReportFormatError

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "docs" / "results" / "baseline_benchmark.md"
FORECAST_PATH = REPO_ROOT / "docs" / "results" / "forecast_analysis.md"
SCREENING_PATH = REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"


class _ReportTextParser(Protocol):
    def __call__(self, text: str, *, source_path: Path) -> object: ...


def _assert_no_dicts(obj: object) -> None:
    if isinstance(obj, dict):
        raise AssertionError(f"Loose dict crossed module boundary: {obj!r}")
    if is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            _assert_no_dicts(getattr(obj, field.name))
    elif isinstance(obj, tuple | list):
        for item in obj:
            _assert_no_dicts(item)


def test_baseline_benchmark_golden_values() -> None:
    report = load_baseline_benchmark(BASELINE_PATH)
    _assert_no_dicts(report)

    assert report.source_path == BASELINE_PATH
    assert report.provenance.neural_commit == "dad5e72ae264a8ea65e783fb2e07714a91f1952f"
    assert report.provenance.lightgbm_commit == "e0edc699eff14cd424e2e9cf2b170bbc2d4dcc54"
    assert (
        report.provenance.series_sha256
        == "91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB"
    )
    assert (
        report.provenance.series_meta_sha256
        == "FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1"
    )

    by_model = {row.model: row for row in report.headline}
    assert by_model["full-retrain"].macro_mase.mean == 0.9171
    assert by_model["full-retrain"].macro_mase.std == 0.0008
    assert by_model["full-retrain"].fits == 53

    assert by_model["static"].macro_mae.mean == 45252.06
    assert by_model["static"].macro_mae.std == 197.97

    assert by_model["persistence"].macro_mase.mean == 1.3785
    assert by_model["persistence"].macro_mase.std is None
    assert by_model["persistence"].fits is None

    assert len(report.runs) == 22

    assert len(report.lightgbm_selection) == 8
    cands = {row.candidate: row for row in report.lightgbm_selection}
    assert cands[0].selected is True
    assert cands[0].eligible is True
    assert cands[0].val_core_macro_mase == 0.6521
    assert cands[0].run_id == "2f1cb1dbf260490fbc2bfa750c2a2120"
    assert cands[7].eligible is False
    assert cands[7].selected is False

    mase_by_model = {row.model: row for row in report.per_tier_macro_mase}
    assert mase_by_model["static"].sparse.mean == 4.1764
    assert mase_by_model["static"].sparse.std == 0.0039

    assert len(report.compute) == 6
    compute_by_model = {row.model: row for row in report.compute}
    assert compute_by_model["full-retrain"].optimizer_steps_total == 50670
    assert compute_by_model["full-retrain"].counters_footnoted is False
    assert compute_by_model["lightgbm (timing)"].optimizer_steps_total == 10600
    assert compute_by_model["lightgbm (timing)"].counters_footnoted is True


def test_forecast_analysis_golden_values() -> None:
    report = load_forecast_analysis(FORECAST_PATH)
    _assert_no_dicts(report)

    assert report.source_path == FORECAST_PATH
    assert report.provenance.git_commit == "73539e445c4ef9e891c51da50ef0450eb2510426"
    assert report.provenance.git_clean is True
    assert report.provenance.bootstrap_b == 10000
    assert report.provenance.bootstrap_seed == 20261128
    assert report.provenance.block_lengths == (20, 5, 60)

    assert len(report.run_ids) == 22
    assert len(report.gate_per_run) == 88
    assert len(report.gate_seed_average) == 32
    assert len(report.headline) == 24

    headline_map = {(row.tier, row.model): row for row in report.headline}
    assert headline_map[("core", "full-retrain")].macro_mase == 0.9171
    assert headline_map[("core", "full-retrain")].macro_mae == 43343.0368
    assert headline_map[("sparse", "lightgbm")].n_valid_mase == 16
    assert headline_map[("sparse", "lightgbm")].n_valid_mae == 31

    assert len(report.bootstrap) == 36
    boot_map = {(row.metric, row.tier, row.pair): row for row in report.bootstrap}
    lgbm_naive = boot_map[("macro_mase", "core", "lightgbm vs naive-retrain")]
    assert lgbm_naive.point_diff == 0.0006
    assert lgbm_naive.ci_l20 == (-0.0042, 0.0070)
    assert lgbm_naive.label == "not distinguishable"

    lgbm_static_mae = boot_map[("macro_mae", "core", "lightgbm vs static")]
    assert lgbm_static_mae.point_diff == 119.5391
    assert lgbm_static_mae.ci_l20 == (-273.7582, 630.6577)

    assert len(report.interpretation) == 18
    interp_map = {(row.tier, row.pair): row for row in report.interpretation}
    lgbm_static_interp = interp_map[("core", "lightgbm vs static")]
    assert lgbm_static_interp.mae_class == "includes_zero"
    assert lgbm_static_interp.mase_class == "negative"
    assert lgbm_static_interp.label == "metric-dependent"

    assert len(report.over_time) == 72
    assert len(report.mase_scale_distributions) == 6
    assert len(report.mase_concentration) == 18
    assert len(report.pairwise_win_counts) == 18
    assert len(report.lower_volume_spearman) == 3
    assert report.lower_volume_spearman[0].rho_point == 0.205
    assert report.lower_volume_spearman[0].n_used == 82
    assert report.lower_volume_spearman[0].verdict == "supported"
    assert len(report.lower_volume_tier_medians) == 3


def test_natural_drift_screening_golden_values() -> None:
    report = load_natural_drift_screening(SCREENING_PATH)
    _assert_no_dicts(report)

    assert report.source_path == SCREENING_PATH
    assert report.provenance.git_commit == "2a3d3da45f72c301cc8e22b9f7d9f71850127a9a"
    assert report.provenance.git_clean is True
    assert report.provenance.ruptures_version == "v1.1.10"
    assert report.parameters.first_screened_tick == 261
    assert report.parameters.last_tick == 1300
    assert report.parameters.recurrence_multiples == (1, 2, 3)

    acct_map = {row.tier: row for row in report.accounting}
    all_acct = acct_map["all"]
    assert all_acct.total == 94
    assert all_acct.screened_non_degenerate == 79
    assert all_acct.screened_with_cp == 47
    assert all_acct.screened_no_cp == 32
    assert all_acct.degenerate == 2
    assert all_acct.introduction == 12
    assert all_acct.insufficient_history == 1

    outcome_map = {row.tier: row for row in report.outcome}
    assert (outcome_map["all"].n_qual, outcome_map["all"].n_strong) == (53, 38)
    assert (outcome_map["core"].n_qual, outcome_map["core"].n_strong) == (37, 31)
    assert (outcome_map["extended"].n_qual, outcome_map["extended"].n_strong) == (13, 7)
    assert (outcome_map["sparse"].n_qual, outcome_map["sparse"].n_strong) == (3, 0)

    assert len(report.change_points) == 83
    assert len(report.events()) == 53
    assert len(report.qualifying_recurrent()) == 10
    assert len(report.non_qualifying()) == 20
    assert len(report.not_screened_series) == 15
    assert len(report.segments) == 53
    assert len(report.series_without_cp) == 32
    assert len(report.limitations) == 4

    first_cp = report.change_points[0]
    assert first_cp.date_start == date(2014, 1, 14)
    assert first_cp.date_end == date(2014, 1, 20)
    assert first_cp.direction == 1

    assert len(report.calibration) == 7
    cal_map = {row.row: row for row in report.calibration}
    assert cal_map["ar1_0.8_null"].measured_pct == 86.5

    assert report.return_days.all_series == 378
    assert report.return_days.eligible_series == 353


@pytest.mark.parametrize(
    ("path", "parser", "header_target", "header_replacement", "row_target"),
    [
        (
            BASELINE_PATH,
            parse_baseline_benchmark,
            "| Model | N Runs |",
            "| Model | Runs |",
            "| static | 5 | 42, 43, 44, 45, 46 |",
        ),
        (
            FORECAST_PATH,
            parse_forecast_analysis,
            "| Tier | Model | Macro-MASE |",
            "| Tier | Model | MASE |",
            "| core | static | 0.9466 |",
        ),
        (
            SCREENING_PATH,
            parse_natural_drift_screening,
            "| Tier | N_qual | N_strong |",
            "| Tier | Qual | N_strong |",
            "| core | 37 | 31 |",
        ),
    ],
)
def test_reports_crlf_equivalence_and_mutation_errors(
    path: Path,
    parser: _ReportTextParser,
    header_target: str,
    header_replacement: str,
    row_target: str,
) -> None:
    raw_bytes = path.read_bytes()
    lf_text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    crlf_text = lf_text.replace("\n", "\r\n")

    parsed_lf = parser(lf_text, source_path=path)
    parsed_crlf = parser(crlf_text, source_path=path)
    assert parsed_lf == parsed_crlf

    bad_header_text = lf_text.replace(header_target, header_replacement, 1)
    assert bad_header_text != lf_text
    with pytest.raises(ReportFormatError) as header_exc:
        parser(bad_header_text, source_path=path)
    assert header_exc.value.file_name == path.name

    bad_row_text = lf_text.replace(row_target, row_target + " EXTRA_CELL |", 1)
    assert bad_row_text != lf_text
    with pytest.raises(ReportFormatError) as row_exc:
        parser(bad_row_text, source_path=path)
    assert row_exc.value.file_name == path.name
