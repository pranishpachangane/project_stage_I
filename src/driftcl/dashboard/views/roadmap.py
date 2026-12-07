"""Roadmap page for the read-only Stage I results explorer."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from driftcl.dashboard.roadmap import RoadmapSummary
from driftcl.dashboard.theme import (
    STATUS_COLORS,
    ProvenanceEntry,
    apply_projector_theme,
    render_provenance_footer,
)


def roadmap_dataframe(roadmap: RoadmapSummary) -> pd.DataFrame:
    """Convert derived milestone rows into a DataFrame for display and testing."""
    return pd.DataFrame(
        [
            {
                "ID": row.id,
                "Milestone": row.name,
                "Tier": row.tier,
                "Status": row.status,
                "Evidence": row.evidence,
                "Done when": row.done_when,
            }
            for row in roadmap.rows
        ]
    )


def timeline_dataframe(roadmap: RoadmapSummary) -> pd.DataFrame:
    """Convert milestone groups and D-031 windows into a DataFrame."""
    return pd.DataFrame(
        [
            {
                "Group": g.group,
                "Milestones": g.milestones,
                "Target Window (D-031)": g.target_window,
                "Status": g.status_summary,
            }
            for g in roadmap.timeline_groups
        ]
    )


def _status_style(val: object) -> str:
    color = STATUS_COLORS.get(str(val), "#111827")
    return f"color: {color}; font-weight: 600;"


def _build_status_strip_chart(roadmap: RoadmapSummary) -> go.Figure:
    status_order = [
        "done",
        "done (evidence in PROJECT_STATE)",
        "partial",
        "see evidence",
        "not started",
    ]
    counts = {
        status: sum(1 for row in roadmap.rows if row.status == status) for status in status_order
    }
    fig = go.Figure()
    for status in status_order:
        count = counts[status]
        if count == 0:
            continue
        fig.add_trace(
            go.Bar(
                y=["BUILD_PLAN rows"],
                x=[count],
                name=f"{status} ({count})",
                orientation="h",
                marker_color=STATUS_COLORS[status],
                text=[f"{count}"],
                textposition="inside",
            )
        )
    fig.update_layout(barmode="stack", showlegend=True)
    fig.update_xaxes(title="Row count", dtick=5)
    fig.update_yaxes(title="")
    return apply_projector_theme(fig, title="Milestone Row Status Breakdown", height=220)


def render_roadmap(*, roadmap: RoadmapSummary) -> None:
    """Render the Roadmap page from parsed docs/BUILD_PLAN.md and docs/PROJECT_STATE.md."""
    st.title("Roadmap")

    st.progress(
        roadmap.done_count / roadmap.total_count if roadmap.total_count else 0.0,
        text=f"{roadmap.done_count} / {roadmap.total_count} rows done",
    )

    counts_summary = (
        f"done: {sum(1 for r in roadmap.rows if r.status == 'done')} · "
        f"done (evidence in PROJECT_STATE): "
        f"{sum(1 for r in roadmap.rows if r.status == 'done (evidence in PROJECT_STATE)')} · "
        f"partial: {sum(1 for r in roadmap.rows if r.status == 'partial')} · "
        f"see evidence: {sum(1 for r in roadmap.rows if r.status == 'see evidence')} · "
        f"not started: {sum(1 for r in roadmap.rows if r.status == 'not started')}"
    )
    st.caption(counts_summary)

    st.plotly_chart(_build_status_strip_chart(roadmap), use_container_width=True)

    st.subheader("Milestone Status Table")
    df = roadmap_dataframe(roadmap)
    styled = df.style.map(_status_style, subset=["Status"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.subheader("Milestone Groups & D-031 Target Schedule")
    st.dataframe(timeline_dataframe(roadmap), use_container_width=True, hide_index=True)

    render_provenance_footer(
        [
            ProvenanceEntry(source_file="docs/BUILD_PLAN.md"),
            ProvenanceEntry(source_file="docs/PROJECT_STATE.md"),
            ProvenanceEntry(source_file="docs/DECISIONS.md"),
        ]
    )
