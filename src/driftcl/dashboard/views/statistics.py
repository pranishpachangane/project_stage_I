"""Statistics page (AN1 paired bootstrap & scale checks) for Stage I explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from driftcl.dashboard.charts import build_bootstrap_forest_plot, build_over_time_chart
from driftcl.dashboard.evidence import ForecastAnalysisReport
from driftcl.dashboard.theme import ProvenanceEntry, render_provenance_footer

_METRIC_OPTIONS = {
    "Macro-MASE": "macro_mase",
    "Macro-MAE": "macro_mae",
}


def interpretation_dataframe(
    forecast: ForecastAnalysisReport,
    *,
    tier: str,
) -> pd.DataFrame:
    """Build Section 5 interpretation table for the selected tier."""
    return pd.DataFrame(
        [
            {
                "Pair (A vs B)": row.pair,
                "MAE Class": row.mae_class,
                "MASE Class": row.mase_class,
                "Label": row.label,
            }
            for row in forecast.interpretation
            if row.tier == tier
        ]
    )


def mase_concentration_dataframe(forecast: ForecastAnalysisReport) -> pd.DataFrame:
    """Build MASE top-3 concentration table with uniform reference 3/N computed in code."""
    return pd.DataFrame(
        [
            {
                "Tier": row.tier,
                "Model": row.model,
                "N Included": row.n_included,
                "Top-3 Share": f"{row.top3_share:.4f}",
                "Uniform Reference (3/N)": f"{3.0 / row.n_included:.4f}",
                "Median MASE": f"{row.median_mase:.4f}",
            }
            for row in forecast.mase_concentration
        ]
    )


def lower_volume_dataframe(forecast: ForecastAnalysisReport) -> pd.DataFrame:
    """Build Section 8 Spearman correlation table with pre-registered vs secondary scope."""
    return pd.DataFrame(
        [
            {
                "Role": row.role,
                "Pair (A vs B)": row.pair,
                "Rho Point": f"{row.rho_point:.3f}",
                "N Used": row.n_used,
                "N Dropped": row.n_dropped,
                "95% CI (L=20)": f"[{row.ci_l20[0]:.3f}, {row.ci_l20[1]:.3f}]",
                "95% CI (L=5)": f"[{row.ci_l5[0]:.3f}, {row.ci_l5[1]:.3f}]",
                "95% CI (L=60)": f"[{row.ci_l60[0]:.3f}, {row.ci_l60[1]:.3f}]",
                "NaN Samples (L=20/5/60)": (
                    f"{row.nan_samples_l20}/{row.nan_samples_l5}/{row.nan_samples_l60}"
                ),
                "Verdict": row.verdict,
                "Comparison Scope": (
                    row.verdict
                    if row.role == "primary"
                    else "secondary, not the pre-registered test"
                ),
            }
            for row in forecast.lower_volume_spearman
        ]
    )


def render_statistics(
    *,
    forecast: ForecastAnalysisReport,
    reading_text: str,
) -> None:
    """Render the Statistics page strictly from ForecastAnalysisReport and reading doc."""
    st.title("Statistics (AN1 Forecast Analysis)")

    st.subheader("Paired Block Bootstrap Differences")
    c_metric, c_tier, c_block = st.columns(3)
    metric_label = c_metric.selectbox(
        "Metric",
        options=list(_METRIC_OPTIONS.keys()),
        index=0,
        key="stats_metric",
    )
    metric_key = _METRIC_OPTIONS[metric_label]
    tier = c_tier.selectbox(
        "Tier",
        options=["core", "extended", "sparse"],
        index=0,
        key="stats_tier",
    )
    block_choices = list(forecast.provenance.block_lengths)
    block_length = c_block.selectbox(
        "Block length L",
        options=block_choices,
        index=block_choices.index(20) if 20 in block_choices else 0,
        key="stats_block_length",
    )

    st.plotly_chart(
        build_bootstrap_forest_plot(
            forecast,
            metric=metric_key,
            tier=tier,
            block_length=block_length,
        ),
        width="stretch",
    )
    prov = forecast.provenance
    st.caption(
        f"Bootstrap settings: B={prov.bootstrap_b}, seed={prov.bootstrap_seed}, "
        f"block_lengths={list(prov.block_lengths)} — "
        "Source: docs/results/forecast_analysis.md — Section 4 Paired Block Bootstrap."
    )

    st.subheader(f"Interpretation Rule — {tier} tier")
    interp_l = forecast.provenance.block_lengths[0]
    st.caption(
        f"interpretable = the two metrics agree on the sign of the difference at L = {interp_l}"
    )
    st.dataframe(
        interpretation_dataframe(forecast, tier=tier),
        width="stretch",
        hide_index=True,
    )

    st.subheader(f"Calendar-Year Macro-MASE Over Time — {tier} tier")
    st.plotly_chart(
        build_over_time_chart(forecast, tier=tier),
        width="stretch",
    )
    st.caption(
        "descriptive, no intervals — "
        "Source: docs/results/forecast_analysis.md — Section 6 Over Time."
    )

    st.subheader("MASE-Scale Check & Top-3 Concentration")
    st.warning("A few series dominate macro-MASE in the extended and sparse tiers.")
    st.dataframe(mase_concentration_dataframe(forecast), width="stretch", hide_index=True)
    st.caption(
        "Source: docs/results/forecast_analysis.md — Section 7 Per-Series MASE Concentration."
    )

    st.subheader("Lower-Volume Hypothesis")
    st.dataframe(lower_volume_dataframe(forecast), width="stretch", hide_index=True)
    st.caption(
        "Source: docs/results/forecast_analysis.md — Section 8 Lower-Volume Hypothesis "
        "(and docs/results/forecast_analysis_reading.md Section 7)."
    )

    with st.expander("Author's reading (verbatim)"):
        st.markdown(reading_text)

    render_provenance_footer(
        [
            ProvenanceEntry(
                source_file="docs/results/forecast_analysis.md",
                commit_sha=forecast.provenance.git_commit,
                git_clean=forecast.provenance.git_clean,
            ),
            ProvenanceEntry(source_file="docs/results/forecast_analysis_reading.md"),
        ]
    )
