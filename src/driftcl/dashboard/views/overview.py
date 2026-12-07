"""Overview page for the read-only Stage I results explorer."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from driftcl.dashboard.evidence import (
    BaselineBenchmarkReport,
    ForecastAnalysisReport,
    NaturalDriftScreeningReport,
)
from driftcl.dashboard.roadmap import RoadmapSummary
from driftcl.dashboard.theme import ProvenanceEntry, render_provenance_footer

STAGE_I_BANNER = (
    "Stage I results explorer. This shows the foundation: data, baselines, analysis and a "
    "labelled drift population. The drift-aware system (detector, retraining loop, online "
    "EWC/replay, serving, live monitoring) is NOT built yet."
)


@dataclass(frozen=True)
class OverviewKpis:
    """Typed Overview KPI values derived from Stage I reports and repository counts."""

    total_series: int
    core_series: int
    extended_series: int
    sparse_series: int
    evaluation_runs: int
    baselines_count: int
    eval_ticks: int
    eval_start_tick: int
    eval_last_tick: int
    drift_events: int
    strong_drift_events: int
    decisions_count: int
    test_functions_count: int


def compute_overview_kpis(
    baseline: BaselineBenchmarkReport,
    screening: NaturalDriftScreeningReport,
    decisions_count: int,
    test_functions_count: int,
) -> OverviewKpis:
    """Derive all Overview KPI values strictly from loaded reports and repository counts."""
    accounting_by_tier = {row.tier: row for row in screening.accounting}
    all_acct = accounting_by_tier["all"]
    core_acct = accounting_by_tier["core"]
    ext_acct = accounting_by_tier["extended"]
    sparse_acct = accounting_by_tier["sparse"]

    events = screening.events()
    strong_events = sum(1 for cp in events if cp.strong)
    eval_ticks = baseline.provenance.last_tick - baseline.provenance.eval_start_tick + 1

    return OverviewKpis(
        total_series=all_acct.total,
        core_series=core_acct.total,
        extended_series=ext_acct.total,
        sparse_series=sparse_acct.total,
        evaluation_runs=len(baseline.runs),
        baselines_count=len(baseline.headline),
        eval_ticks=eval_ticks,
        eval_start_tick=baseline.provenance.eval_start_tick,
        eval_last_tick=baseline.provenance.last_tick,
        drift_events=len(events),
        strong_drift_events=strong_events,
        decisions_count=decisions_count,
        test_functions_count=test_functions_count,
    )


def build_status_groups(
    roadmap: RoadmapSummary,
) -> tuple[list[str], list[str], list[str]]:
    """Partition Roadmap rows into Done, Partly built (partial), and Not started lists."""
    done_items: list[str] = []
    partial_items: list[str] = []
    not_started_items: list[str] = []
    for row in roadmap.rows:
        if row.status == "done":
            done_items.append(f"**{row.id}** — {row.name}")
        elif row.status == "partial":
            detail = row.status_label if row.status_label != "partial" else row.evidence
            partial_items.append(f"**{row.id}** — {row.name} ({detail})")
        elif row.status == "not started":
            not_started_items.append(f"**{row.id}** — {row.name}")
        else:
            raise ValueError(f"Unexpected roadmap status for Overview: {row.id}: {row.status!r}")
    return done_items, partial_items, not_started_items


def render_overview(
    *,
    baseline: BaselineBenchmarkReport,
    forecast: ForecastAnalysisReport,
    screening: NaturalDriftScreeningReport,
    roadmap: RoadmapSummary,
    decisions_count: int,
    test_functions_count: int,
) -> None:
    """Render the Overview page from loaded Stage I evidence."""
    st.title("Stage I Results Explorer — Overview")
    st.warning(STAGE_I_BANNER)

    kpis = compute_overview_kpis(
        baseline=baseline,
        screening=screening,
        decisions_count=decisions_count,
        test_functions_count=test_functions_count,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Series (all tiers)",
        f"{kpis.total_series}",
        help=(
            f"core {kpis.core_series} | "
            f"extended {kpis.extended_series} | "
            f"sparse {kpis.sparse_series}"
        ),
    )
    c1.caption(
        f"core {kpis.core_series} · extended {kpis.extended_series} · sparse {kpis.sparse_series}"
    )
    c2.metric("Evaluation runs", f"{kpis.evaluation_runs}")
    c3.metric("Baselines", f"{kpis.baselines_count}")
    c4.metric(
        "Evaluation window ticks",
        f"{kpis.eval_ticks}",
    )
    c4.caption(f"ticks {kpis.eval_start_tick}..{kpis.eval_last_tick}")

    c5, c6, c7, _c8 = st.columns(4)
    c5.metric("Natural-drift events", f"{kpis.drift_events}")
    c5.caption(f"strong events: {kpis.strong_drift_events}")
    c6.metric("Decisions", f"{kpis.decisions_count}")
    c7.metric("Test functions", f"{kpis.test_functions_count}")

    st.subheader("Project Scope Status (from Roadmap)")
    done_items, partial_items, not_started_items = build_status_groups(roadmap)
    col_done, col_partial, col_missing = st.columns(3)
    with col_done:
        st.markdown("**Done**")
        st.markdown("\n".join(f"- {item}" for item in done_items))
    with col_partial:
        st.markdown("**Partly built (partial)**")
        st.markdown("\n".join(f"- {item}" for item in partial_items))
    with col_missing:
        st.markdown("**Not started**")
        st.markdown("\n".join(f"- {item}" for item in not_started_items))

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
            ProvenanceEntry(source_file="docs/BUILD_PLAN.md"),
            ProvenanceEntry(source_file="docs/PROJECT_STATE.md"),
            ProvenanceEntry(source_file="docs/DECISIONS.md"),
        ]
    )
