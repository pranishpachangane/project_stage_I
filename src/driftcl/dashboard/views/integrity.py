"""Integrity page for live cross-document and local-parquet verification."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import streamlit as st

from driftcl.dashboard.evidence import (
    BaselineBenchmarkReport,
    ForecastAnalysisReport,
    NaturalDriftScreeningReport,
)
from driftcl.dashboard.integrity import IntegrityCheck
from driftcl.dashboard.theme import ProvenanceEntry, render_provenance_footer


def status_label(passed: bool | None) -> str:
    """Format tri-state integrity outcome without turning unchecked into PASS."""
    if passed is True:
        return "PASS"
    if passed is False:
        return "FAIL"
    return "NOT CHECKED"


def integrity_dataframe(checks: Sequence[IntegrityCheck]) -> pd.DataFrame:
    """Convert IntegrityCheck records into a DataFrame for display and testing."""
    return pd.DataFrame(
        [
            {
                "Claim": chk.name,
                "Source A": chk.a_value,
                "Source B": chk.b_value,
                "Status": status_label(chk.passed),
                "Detail": chk.detail,
            }
            for chk in checks
        ]
    )


def _status_cell_style(val: object) -> str:
    label = str(val)
    if label == "FAIL":
        return "background-color: #FADBD8; color: #922B21; font-weight: 700;"
    if label == "PASS":
        return "background-color: #D5F5E3; color: #1E8449; font-weight: 700;"
    return "background-color: #EAECEE; color: #566573; font-weight: 600;"


def render_integrity(
    *,
    checks: Sequence[IntegrityCheck],
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
    screening: NaturalDriftScreeningReport,
) -> None:
    """Render the Integrity page with explicit red highlighting on any FAIL."""
    st.title("Integrity Checks")

    n_pass = sum(1 for c in checks if c.passed is True)
    n_fail = sum(1 for c in checks if c.passed is False)
    n_unchecked = sum(1 for c in checks if c.passed is None)

    c1, c2, c3 = st.columns(3)
    c1.metric("PASS", f"{n_pass}")
    c2.metric("FAIL", f"{n_fail}")
    c3.metric("NOT CHECKED", f"{n_unchecked}")

    failing = [c for c in checks if c.passed is False]
    if failing:
        st.error(
            "Integrity failures detected: " + "; ".join(f"{c.name} ({c.detail})" for c in failing)
        )

    df = integrity_dataframe(checks)
    styled = df.style.map(_status_cell_style, subset=["Status"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    render_provenance_footer(
        [
            ProvenanceEntry(
                source_file="docs/results/baseline_benchmark.md",
                commit_sha=baseline.provenance.neural_commit,
                git_clean=baseline.provenance.neural_git_clean,
                note="M3 neural runs",
            ),
            ProvenanceEntry(
                source_file="docs/results/baseline_benchmark.md",
                commit_sha=baseline.provenance.lightgbm_commit,
                git_clean=baseline.provenance.lightgbm_git_clean,
                note="M8a LightGBM runs",
            ),
            ProvenanceEntry(
                source_file="docs/results/forecast_analysis.md",
                commit_sha=forecast.provenance.git_commit,
                git_clean=forecast.provenance.git_clean,
            ),
            ProvenanceEntry(
                source_file="docs/results/natural_drift_screening.md",
                commit_sha=screening.provenance.git_commit,
                git_clean=screening.provenance.git_clean,
            ),
        ]
    )
