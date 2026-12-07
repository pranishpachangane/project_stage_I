"""Streamlit entrypoint for the read-only Stage I results explorer."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from driftcl.dashboard.evidence import (
    BaselineBenchmarkReport,
    ForecastAnalysisReport,
    NaturalDriftScreeningReport,
    load_baseline_benchmark,
    load_forecast_analysis,
    load_natural_drift_screening,
)
from driftcl.dashboard.integrity import IntegrityCheck, run_all_integrity_checks
from driftcl.dashboard.md_tables import read_text
from driftcl.dashboard.roadmap import (
    RoadmapSummary,
    count_decisions,
    count_test_functions,
    load_roadmap,
)
from driftcl.dashboard.theme import find_repo_root, inject_projector_css
from driftcl.dashboard.views.baselines import render_baselines
from driftcl.dashboard.views.integrity import render_integrity
from driftcl.dashboard.views.overview import render_overview
from driftcl.dashboard.views.roadmap import render_roadmap
from driftcl.dashboard.views.statistics import render_statistics


@st.cache_data
def get_baseline_report(repo_root_str: str) -> BaselineBenchmarkReport:
    """Load and cache docs/results/baseline_benchmark.md."""
    return load_baseline_benchmark(
        Path(repo_root_str) / "docs" / "results" / "baseline_benchmark.md"
    )


@st.cache_data
def get_forecast_report(repo_root_str: str) -> ForecastAnalysisReport:
    """Load and cache docs/results/forecast_analysis.md."""
    return load_forecast_analysis(Path(repo_root_str) / "docs" / "results" / "forecast_analysis.md")


@st.cache_data
def get_forecast_reading_text(repo_root_str: str) -> str:
    """Load and cache docs/results/forecast_analysis_reading.md verbatim."""
    return read_text(Path(repo_root_str) / "docs" / "results" / "forecast_analysis_reading.md")


@st.cache_data
def get_screening_report(repo_root_str: str) -> NaturalDriftScreeningReport:
    """Load and cache docs/results/natural_drift_screening.md."""
    return load_natural_drift_screening(
        Path(repo_root_str) / "docs" / "results" / "natural_drift_screening.md"
    )


@st.cache_data
def get_roadmap_summary(repo_root_str: str) -> RoadmapSummary:
    """Load and cache BUILD_PLAN + PROJECT_STATE + D-031 roadmap summary."""
    root = Path(repo_root_str)
    return load_roadmap(
        root / "docs" / "BUILD_PLAN.md",
        root / "docs" / "PROJECT_STATE.md",
        root / "docs" / "DECISIONS.md",
        repo_root=root,
    )


@st.cache_data
def get_decisions_count(repo_root_str: str) -> int:
    """Count and cache decision headings in docs/DECISIONS.md."""
    return count_decisions(Path(repo_root_str) / "docs" / "DECISIONS.md")


@st.cache_data
def get_test_functions_count(repo_root_str: str) -> int:
    """Count and cache AST test_* functions in tests/."""
    return count_test_functions(Path(repo_root_str) / "tests")


def get_integrity_checks(repo_root_str: str) -> tuple[IntegrityCheck, ...]:
    """Compute live integrity checks (local parquet presence checked without stale cache)."""
    root = Path(repo_root_str)
    return run_all_integrity_checks(
        baseline=get_baseline_report(repo_root_str),
        forecast=get_forecast_report(repo_root_str),
        screening=get_screening_report(repo_root_str),
        processed_dir=root / "data" / "processed",
    )


def _overview_page() -> None:
    root_str = str(find_repo_root())
    render_overview(
        baseline=get_baseline_report(root_str),
        forecast=get_forecast_report(root_str),
        screening=get_screening_report(root_str),
        roadmap=get_roadmap_summary(root_str),
        decisions_count=get_decisions_count(root_str),
        test_functions_count=get_test_functions_count(root_str),
    )


def _baselines_page() -> None:
    root_str = str(find_repo_root())
    render_baselines(baseline=get_baseline_report(root_str))


def _statistics_page() -> None:
    root_str = str(find_repo_root())
    render_statistics(
        forecast=get_forecast_report(root_str),
        reading_text=get_forecast_reading_text(root_str),
    )


def _roadmap_page() -> None:
    root_str = str(find_repo_root())
    render_roadmap(roadmap=get_roadmap_summary(root_str))


def _integrity_page() -> None:
    root_str = str(find_repo_root())
    render_integrity(
        checks=get_integrity_checks(root_str),
        baseline=get_baseline_report(root_str),
        forecast=get_forecast_report(root_str),
        screening=get_screening_report(root_str),
    )


def main() -> None:
    """Configure Streamlit shell and navigate between Stage I pages."""
    st.set_page_config(
        page_title="Stage I Results Explorer (driftcl)",
        layout="wide",
    )
    inject_projector_css()

    pages = [
        st.Page(_overview_page, title="Overview", url_path="overview", default=True),
        st.Page(_baselines_page, title="Baselines", url_path="baselines"),
        st.Page(_statistics_page, title="Statistics", url_path="statistics"),
        st.Page(_roadmap_page, title="Roadmap", url_path="roadmap"),
        st.Page(_integrity_page, title="Integrity", url_path="integrity"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
