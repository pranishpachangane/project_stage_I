"""Tests for D-031 banner invariant and Streamlit app/view rendering."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from driftcl.dashboard.evidence import (
    load_baseline_benchmark,
    load_forecast_analysis,
    load_natural_drift_screening,
)
from driftcl.dashboard.integrity import run_all_integrity_checks
from driftcl.dashboard.roadmap import (
    count_decisions,
    count_test_functions,
    d031_confirms_no_drift_system,
    load_roadmap,
)
from driftcl.dashboard.views.overview import (
    STAGE_I_BANNER,
    build_exists_vs_missing_lists,
    compute_overview_kpis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "src" / "driftcl" / "dashboard" / "app.py"
DECISIONS_PATH = REPO_ROOT / "docs" / "DECISIONS.md"


def test_d031_still_states_no_drift_aware_system_exists() -> None:
    assert d031_confirms_no_drift_system(DECISIONS_PATH) is True


def test_overview_kpis_and_exists_missing_derived_without_processed_data() -> None:
    baseline = load_baseline_benchmark(REPO_ROOT / "docs" / "results" / "baseline_benchmark.md")
    screening = load_natural_drift_screening(
        REPO_ROOT / "docs" / "results" / "natural_drift_screening.md"
    )
    roadmap = load_roadmap(
        REPO_ROOT / "docs" / "BUILD_PLAN.md",
        REPO_ROOT / "docs" / "PROJECT_STATE.md",
        DECISIONS_PATH,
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
    assert kpis.decisions_count >= 34
    assert kpis.test_functions_count >= 374

    exists_items, missing_items = build_exists_vs_missing_lists(roadmap)
    assert any("**M5-1c**" in item for item in exists_items)
    assert any("**M5-2**" in item for item in missing_items)
    assert any("**M12**" in item for item in missing_items)


def test_app_file_renders_overview_with_banner() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    warning_texts = [w.value for w in at.warning]
    assert STAGE_I_BANNER in warning_texts
    metric_labels = [m.label for m in at.metric]
    assert "Test functions" in metric_labels


def _run_roadmap_page_for_test() -> None:
    from driftcl.dashboard.roadmap import load_roadmap
    from driftcl.dashboard.theme import find_repo_root
    from driftcl.dashboard.views.roadmap import render_roadmap

    root = find_repo_root()
    roadmap = load_roadmap(
        root / "docs" / "BUILD_PLAN.md",
        root / "docs" / "PROJECT_STATE.md",
        root / "docs" / "DECISIONS.md",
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


def test_roadmap_and_integrity_pages_render_via_apptest() -> None:
    at_roadmap = AppTest.from_function(_run_roadmap_page_for_test, default_timeout=15)
    at_roadmap.run()
    assert not at_roadmap.exception
    assert len(at_roadmap.dataframe) == 2

    at_integrity = AppTest.from_function(_run_integrity_page_for_test, default_timeout=15)
    at_integrity.run()
    assert not at_integrity.exception
    assert not at_integrity.error
    assert len(at_integrity.dataframe) == 1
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
    checks = run_all_integrity_checks(
        baseline, forecast, screening, processed_dir=REPO_ROOT / "nonexistent_dir"
    )
    assert sum(1 for c in checks if c.passed is True) == 7
    assert sum(1 for c in checks if c.passed is None) == 1
