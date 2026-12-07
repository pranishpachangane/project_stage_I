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


def sort_checks_fail_first(checks: Sequence[IntegrityCheck]) -> list[IntegrityCheck]:
    """Sort FAIL rows first, then NOT CHECKED, then PASS, preserving relative order."""

    def _key(chk: IntegrityCheck) -> int:
        if chk.passed is False:
            return 0
        if chk.passed is None:
            return 1
        return 2

    return sorted(checks, key=_key)


def integrity_dataframe(checks: Sequence[IntegrityCheck]) -> pd.DataFrame:
    """Convert IntegrityCheck records into compact Status-first columns."""
    ordered = sort_checks_fail_first(checks)
    return pd.DataFrame(
        [
            {
                "Status": status_label(chk.passed),
                "Claim": chk.name,
                "Detail": chk.detail,
            }
            for chk in ordered
        ]
    )


def _row_style(row: pd.Series) -> list[str]:
    label = str(row["Status"])
    if label == "FAIL":
        style = "background-color: #FADBD8; color: #922B21; font-weight: 700;"
    elif label == "PASS":
        style = "background-color: #D5F5E3; color: #1E8449; font-weight: 600;"
    else:
        style = "background-color: #EAECEE; color: #566573; font-weight: 600;"
    return [style if col == "Status" or label == "FAIL" else "" for col in row.index]


def render_integrity(
    *,
    checks: Sequence[IntegrityCheck],
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
    screening: NaturalDriftScreeningReport,
) -> None:
    """Render the Integrity page with Status first, FAIL rows red and sorted first."""
    st.title("Integrity Checks")

    ordered = sort_checks_fail_first(checks)
    n_pass = sum(1 for c in ordered if c.passed is True)
    n_fail = sum(1 for c in ordered if c.passed is False)
    n_unchecked = sum(1 for c in ordered if c.passed is None)

    c1, c2, c3 = st.columns(3)
    c1.metric("PASS", f"{n_pass}")
    c2.metric("FAIL", f"{n_fail}")
    c3.metric("NOT CHECKED", f"{n_unchecked}")

    failing = [c for c in ordered if c.passed is False]
    if failing:
        st.error(
            "Integrity failures detected: " + "; ".join(f"{c.name} ({c.detail})" for c in failing)
        )

    df = integrity_dataframe(ordered)
    styled = df.style.apply(_row_style, axis=1)
    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        column_config={
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Claim": st.column_config.TextColumn("Claim", width="medium"),
            "Detail": st.column_config.TextColumn("Detail", width="large"),
        },
    )

    st.subheader("Show compared values")
    for chk in ordered:
        lbl = status_label(chk.passed)
        with st.expander(f"[{lbl}] {chk.name} — Show compared values"):
            st.markdown(f"**Source A**: `{chk.a_value}`")
            st.markdown(f"**Source B**: `{chk.b_value}`")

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
