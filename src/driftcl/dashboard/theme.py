"""Shared projector-friendly chart theme, colour-blind-safe palette, and UI helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# Okabe-Ito colour-blind-safe palette fixed across all Stage I dashboard views.
MODEL_COLORS: dict[str, str] = {
    "persistence": "#7F7F7F",
    "seasonal-naive": "#E69F00",
    "static": "#56B4E9",
    "full-retrain": "#0072B2",
    "naive-retrain": "#009E73",
    "lightgbm": "#D55E00",
}

STATUS_COLORS: dict[str, str] = {
    "PASS": "#009E73",
    "FAIL": "#D55E00",
    "NOT CHECKED": "#7F7F7F",
    "done": "#009E73",
    "done (evidence in PROJECT_STATE)": "#0072B2",
    "partial": "#E69F00",
    "see evidence": "#CC79A7",
    "not started": "#7F7F7F",
}


@dataclass(frozen=True)
class ProvenanceEntry:
    """Source file and optional recorded commit/clean state for page footers."""

    source_file: str
    commit_sha: str | None = None
    git_clean: bool | None = None
    note: str | None = None


def find_repo_root(start: Path | None = None) -> Path:
    """Resolve the repository root relative to this module without hard-coded paths."""
    anchor = Path(__file__).resolve() if start is None else Path(start).resolve()
    for candidate in (anchor, *anchor.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "docs").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repository root from {anchor}")


def apply_projector_theme(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 420,
) -> go.Figure:
    """Apply large-font, high-contrast layout settings suitable for projector display."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title={"text": title, "font": {"size": 20}} if title else None,
        font={"size": 15, "color": "#111827"},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin={"l": 56, "r": 24, "t": 56 if title else 28, "b": 48},
        legend={"font": {"size": 14}},
    )
    fig.update_xaxes(title_font={"size": 16}, tickfont={"size": 14}, gridcolor="#E5E7EB")
    fig.update_yaxes(title_font={"size": 16}, tickfont={"size": 14}, gridcolor="#E5E7EB")
    return fig


def inject_projector_css() -> None:
    """Set readable projector typography and clean spacing without external assets."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.9rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_provenance_footer(entries: Sequence[ProvenanceEntry]) -> None:
    """Render a consistent provenance footer at the bottom of every page."""
    st.divider()
    st.caption("Provenance")
    lines: list[str] = []
    for entry in entries:
        parts = [f"`{entry.source_file}`"]
        if entry.commit_sha is not None:
            clean_str = "unknown" if entry.git_clean is None else str(entry.git_clean)
            parts.append(f"commit `{entry.commit_sha}` (`clean={clean_str}`)")
        else:
            parts.append("commit/clean not recorded in file")
        if entry.note:
            parts.append(entry.note)
        lines.append(" — ".join(parts))
    st.markdown("\n".join(f"- {line}" for line in lines))
