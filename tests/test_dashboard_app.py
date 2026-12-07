"""Tests for D-031 banner invariant, page layouts, and Streamlit AppTest rendering."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from driftcl.dashboard.evidence import (
    load_baseline_benchmark,
    load_forecast_analysis,
    load_natural_drift_screening,
)
from driftcl.dashboard.integrity import run_all_integrity_checks
from driftcl.dashboard.md_tables import read_text
from driftcl.dashboard.roadmap import (
    count_decisions,
    count_test_functions,
    d031_confirms_no_drift_system,
    load_roadmap,
)
from driftcl.dashboard.views.integrity import integrity_dataframe
from driftcl.dashboard.views.overview import (
    STAGE_I_BANNER,
    build_status_groups,
    compute_overview_kpis,
)
from driftcl.dashboard.views.roadmap import ROADMAP_TABLE_CAPTION

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "src" / "driftcl" / "dashboard" / "app.py"
DECISIONS_PATH = REPO_ROOT / "docs" / "DECISIONS.md"


def test_d031_still_states_no_drift_aware_system_exists() -> None:
    assert d031_confirms_no_drift_system(DECISIONS_PATH) is True


def test_overview_kpis_and_three_status_groups() -> None:
    baseline = load_baseline_benchmark(REPO_ROOT / "docs" / "results" / "baseline_benchmark.md")
    screening = load_natural_drift_screening(
        REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"
    )
    roadmap = load_roadmap(
        REPO_ROOT / "docs" / "BUILD_PLAN.md",
        REPO_ROOT / "docs" / "PROJECT_STATE.md",
        DECISIONS_PATH,
        repo_root=REPO_ROOT,
    )
    kpis = compute_overview_kpis(
        baseline=baseline,
        screening=screening,
        decisions_count=count_decisions(DECISIONS_PATH),
        test_functions_count=count_test_functions(REPO_ROOT / "tests"),
    )
    assert kpis.total_series == 94
    assert kpis.core_series == 41
    assert kpis.extended_series == 22
    assert kpis.sparse_series == 31
    assert kpis.evaluation_runs == 22
    assert kpis.baselines_count == 6
    assert kpis.eval_ticks == 1044
    assert kpis.drift_events == 53
    assert kpis.strong_drift_events == 38
    assert kpis.decisions_count >= 35
    assert kpis.test_functions_count >= 384

    done_items, partial_items, not_started_items = build_status_groups(roadmap)
    assert any("**M4**" in item for item in done_items)
    assert any("**M5-1c**" in item for item in done_items)
    assert any("**M8**" in item and "LightGBM part done" in item for item in partial_items)
    assert any("**M5**" in item for item in partial_items)
    assert any("**M5-2**" in item for item in not_started_items)
    assert any("**M12**" in item for item in not_started_items)
    for item in (*done_items, *partial_items, *not_started_items):
        assert "see evidence" not in item


def test_integrity_layout_status_first_and_fail_sorted_first(tmp_path: Path) -> None:
    baseline = load_baseline_benchmark(REPO_ROOT / "docs" / "results" / "baseline_benchmark.md")
    forecast = load_forecast_analysis(REPO_ROOT / "docs" / "results" / "forecast_analysis.md")
    screening = load_natural_drift_screening(
        REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"
    )
    bad_runs = (replace(baseline.runs[0], run_id="0" * 32), *baseline.runs[1:])
    checks = run_all_integrity_checks(
        replace(baseline, runs=bad_runs),
        forecast,
        screening,
        processed_dir=tmp_path / "absent",
    )
    df = integrity_dataframe(checks)
    assert list(df.columns) == ["Status", "Claim", "Detail"]
    assert df.iloc[0]["Status"] == "FAIL"
    assert df.iloc[1]["Status"] == "NOT CHECKED"


def test_app_file_renders_overview_with_banner() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    warning_texts = [w.value for w in at.warning]
    assert STAGE_I_BANNER in warning_texts
    metric_labels = [m.label for m in at.metric]
    assert "Test functions" in metric_labels


def _run_baselines_page_for_test() -> None:
    from driftcl.dashboard.evidence import load_baseline_benchmark
    from driftcl.dashboard.theme import find_repo_root
    from driftcl.dashboard.views.baselines import render_baselines

    root = find_repo_root()
    baseline = load_baseline_benchmark(root / "docs" / "results" / "baseline_benchmark.md")
    render_baselines(baseline=baseline)


def _run_statistics_page_for_test() -> None:
    from driftcl.dashboard.evidence import load_forecast_analysis
    from driftcl.dashboard.md_tables import read_text
    from driftcl.dashboard.theme import find_repo_root
    from driftcl.dashboard.views.statistics import render_statistics

    root = find_repo_root()
    forecast = load_forecast_analysis(root / "docs" / "results" / "forecast_analysis.md")
    reading = read_text(root / "docs" / "results" / "forecast_analysis_reading.md")
    render_statistics(forecast=forecast, reading_text=reading)


def _run_roadmap_page_for_test() -> None:
    from driftcl.dashboard.roadmap import load_roadmap
    from driftcl.dashboard.theme import find_repo_root
    from driftcl.dashboard.views.roadmap import render_roadmap

    root = find_repo_root()
    roadmap = load_roadmap(
        root / "docs" / "BUILD_PLAN.md",
        root / "docs" / "PROJECT_STATE.md",
        root / "docs" / "DECISIONS.md",
        repo_root=root,
    )
    render_roadmap(roadmap=roadmap)


def _run_integrity_page_for_test() -> None:
    import tempfile
    from pathlib import Path

    from driftcl.dashboard.evidence import (
        load_baseline_benchmark,
        load_forecast_analysis,
        load_natural_drift_screening,
    )
    from driftcl.dashboard.integrity import run_all_integrity_checks
    from driftcl.dashboard.theme import find_repo_root
    from driftcl.dashboard.views.integrity import render_integrity

    root = find_repo_root()
    baseline = load_baseline_benchmark(root / "docs" / "results" / "baseline_benchmark.md")
    forecast = load_forecast_analysis(root / "docs" / "results" / "forecast_analysis.md")
    screening = load_natural_drift_screening(
        root / "docs" / "results" / "natural_drift_screening.md"
    )
    with tempfile.TemporaryDirectory() as tmp:
        checks = run_all_integrity_checks(
            baseline, forecast, screening, processed_dir=Path(tmp) / "absent"
        )
    render_integrity(
        checks=checks,
        baseline=baseline,
        forecast=forecast,
        screening=screening,
    )


def test_baselines_page_apptest_and_caution_selector() -> None:
    at = AppTest.from_function(_run_baselines_page_for_test, default_timeout=15)
    at.run()
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Core-Tier Headline Results" in subheaders
    assert "Core Macro-MASE by Model" in subheaders
    assert "Per-Tier Explorer" in subheaders
    assert "Compute & Reproducibility (Timing Session)" in subheaders
    assert "LightGBM Warm-Up Selection (M8a)" in subheaders
    assert not at.warning

    at.selectbox(key="baselines_tier").set_value("sparse")
    at.selectbox(key="baselines_metric").set_value("Macro-MASE")
    at.run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert (
        "Macro-MASE in this tier is concentrated in a few series; "
        "read it together with the Statistics page."
    ) in warnings


def test_statistics_page_apptest_and_selectors() -> None:
    at = AppTest.from_function(_run_statistics_page_for_test, default_timeout=15)
    at.run()
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Paired Block Bootstrap Differences" in subheaders
    assert "Interpretation Rule — core tier" in subheaders
    assert "MASE-Scale Check & Top-3 Concentration" in subheaders
    assert "Lower-Volume Hypothesis" in subheaders
    assert any(
        "A few series dominate macro-MASE in the extended and sparse tiers." in w.value
        for w in at.warning
    )

    reading_text = read_text(REPO_ROOT / "docs" / "results" / "forecast_analysis_reading.md")
    expander_mds = [md.value.strip() for exp in at.expander for md in exp.markdown]
    assert reading_text.strip() in expander_mds

    at.selectbox(key="stats_metric").set_value("Macro-MAE")
    at.selectbox(key="stats_tier").set_value("extended")
    at.selectbox(key="stats_block_length").set_value(60)
    at.run()
    assert not at.exception
    assert "Interpretation Rule — extended tier" in [s.value for s in at.subheader]


def test_roadmap_and_integrity_pages_render_via_apptest() -> None:
    at_roadmap = AppTest.from_function(_run_roadmap_page_for_test, default_timeout=15)
    at_roadmap.run()
    assert not at_roadmap.exception
    assert ROADMAP_TABLE_CAPTION in [s.value for s in at_roadmap.subheader]
    assert len(at_roadmap.dataframe) == 2
    assert "see evidence" not in set(at_roadmap.dataframe[0].value["Status"].tolist())
    assert "Source" in list(at_roadmap.dataframe[0].value.columns)
    assert all("%" not in c.value for c in at_roadmap.caption)

    at_integrity = AppTest.from_function(_run_integrity_page_for_test, default_timeout=15)
    at_integrity.run()
    assert not at_integrity.exception
    assert not at_integrity.error
    assert len(at_integrity.dataframe) == 1
    assert list(at_integrity.dataframe[0].value.columns)[0] == "Status"
    metric_map = {m.label: m.value for m in at_integrity.metric}
    assert metric_map["PASS"] == "7"
    assert metric_map["FAIL"] == "0"
    assert metric_map["NOT CHECKED"] == "1"


def test_integrity_helper_runs_without_ui() -> None:
    baseline = load_baseline_benchmark(REPO_ROOT / "docs" / "results" / "baseline_benchmark.md")
    forecast = load_forecast_analysis(REPO_ROOT / "docs" / "results" / "forecast_analysis.md")
    screening = load_natural_drift_screening(
        REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"
    )
    with tempfile.TemporaryDirectory() as tmp:
        checks = run_all_integrity_checks(
            baseline, forecast, screening, processed_dir=Path(tmp) / "absent"
        )
    assert sum(1 for c in checks if c.passed is True) == 7
    assert sum(1 for c in checks if c.passed is None) == 1
