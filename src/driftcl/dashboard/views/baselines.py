"""Baselines page for the read-only Stage I results explorer."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from driftcl.dashboard.charts import build_core_mase_dot_plot, build_tier_metric_chart
from driftcl.dashboard.evidence import BaselineBenchmarkReport, MetricEstimate
from driftcl.dashboard.theme import ProvenanceEntry, render_provenance_footer


@dataclass(frozen=True)
class ComputeRatioRow:
    """Within-family MLP compute ratio derived directly from logged counts."""

    comparison: str
    steps_formula: str
    steps_ratio: float
    samples_formula: str
    samples_ratio: float


def _format_estimate(est: MetricEstimate, *, decimals: int) -> str:
    if est.std is None:
        return f"{est.mean:.{decimals}f}"
    return f"{est.mean:.{decimals}f} ± {est.std:.{decimals}f}"


def headline_dataframe(baseline: BaselineBenchmarkReport) -> pd.DataFrame:
    """Build the core-tier headline table DataFrame."""
    return pd.DataFrame(
        [
            {
                "Model": row.model,
                "N Runs": row.n_runs,
                "Seeds": ", ".join(str(s) for s in row.seeds),
                "Macro-MAE": _format_estimate(row.macro_mae, decimals=2),
                "Pooled RMSE": _format_estimate(row.pooled_rmse, decimals=2),
                "Pooled WAPE (%)": _format_estimate(row.pooled_wape_pct, decimals=2),
                "Macro-MASE": _format_estimate(row.macro_mase, decimals=4),
                "Fits": str(row.fits) if row.fits is not None else "N/A",
            }
            for row in baseline.headline
        ]
    )


def compute_within_family_ratios(
    baseline: BaselineBenchmarkReport,
) -> tuple[ComputeRatioRow, ...]:
    """Compute exact within-family MLP step and sample ratios from logged counts."""
    by_model = {row.model: row for row in baseline.compute}
    pairs = (
        ("full-retrain vs naive-retrain", "full-retrain", "naive-retrain"),
        ("full-retrain vs static", "full-retrain", "static"),
        ("naive-retrain vs static", "naive-retrain", "static"),
    )
    ratios: list[ComputeRatioRow] = []
    for label, num_model, den_model in pairs:
        num = by_model[num_model]
        den = by_model[den_model]
        ratios.append(
            ComputeRatioRow(
                comparison=label,
                steps_formula=f"{num.optimizer_steps_total:,} / {den.optimizer_steps_total:,}",
                steps_ratio=num.optimizer_steps_total / den.optimizer_steps_total,
                samples_formula=f"{num.train_samples_total:,} / {den.train_samples_total:,}",
                samples_ratio=num.train_samples_total / den.train_samples_total,
            )
        )
    return tuple(ratios)


def compute_dataframe(baseline: BaselineBenchmarkReport) -> pd.DataFrame:
    """Build the compute-and-reproducibility DataFrame preserving LightGBM counter footnotes."""
    return pd.DataFrame(
        [
            {
                "Model": row.model,
                "N": row.n_runs,
                "Fit Wall Time Min (s)": f"{row.fit_wall_time_min_s:.2f}",
                "Fit Wall Time Median (s)": f"{row.fit_wall_time_median_s:.2f}",
                "Fit Wall Time Max (s)": f"{row.fit_wall_time_max_s:.2f}",
                "Spread (Max/Min)": f"{row.spread_max_over_min:.2f}x",
                "Optimizer Steps Total": (
                    f"{row.optimizer_steps_total:,}*"
                    if row.counters_footnoted
                    else f"{row.optimizer_steps_total:,}"
                ),
                "Train Samples Total": (
                    f"{row.train_samples_total:,}*"
                    if row.counters_footnoted
                    else f"{row.train_samples_total:,}"
                ),
            }
            for row in baseline.compute
        ]
    )


def lightgbm_selection_dataframe(baseline: BaselineBenchmarkReport) -> pd.DataFrame:
    """Build the LightGBM warm-up selection DataFrame."""
    return pd.DataFrame(
        [
            {
                "Candidate": row.candidate,
                "num_leaves": row.num_leaves,
                "learning_rate": f"{row.learning_rate:.2f}",
                "n_estimators": row.n_estimators,
                "min_child_samples": row.min_child_samples,
                "Complexity Product": f"{row.complexity_product:,}",
                "Val Core Macro-MASE": f"{row.val_core_macro_mase:.4f}",
                "Eligible": "Yes" if row.eligible else "No (> 2% tol)",
                "Selected": "Yes (Winner)" if row.selected else "No",
                "MLflow Run ID": row.run_id,
            }
            for row in baseline.lightgbm_selection
        ]
    )


def _highlight_selection_row(row: pd.Series) -> list[str]:
    if str(row["Selected"]).startswith("Yes"):
        style = "background-color: #D5F5E3; color: #1E8449; font-weight: 600;"
    elif str(row["Eligible"]).startswith("No"):
        style = "background-color: #FADBD8; color: #922B21;"
    else:
        style = ""
    return [style for _ in row.index]


def render_baselines(*, baseline: BaselineBenchmarkReport) -> None:
    """Render the Baselines page strictly from BaselineBenchmarkReport."""
    st.title("Baselines (M3 / M8a)")

    st.subheader("Core-Tier Headline Results")
    st.dataframe(headline_dataframe(baseline), width="stretch", hide_index=True)
    st.caption(
        "± is the sample standard deviation across seeds (ddof=1). "
        "Reference baselines are deterministic and ran once. The interval covers seed "
        "variation only, not evaluation-window uncertainty: there is a single chronological "
        "evaluation window."
    )

    st.subheader("Core Macro-MASE by Model")
    include_ref = st.toggle(
        "Include reference baselines (persistence, seasonal-naive)",
        value=False,
        key="baselines_include_reference",
    )
    st.plotly_chart(
        build_core_mase_dot_plot(baseline, include_reference=include_ref),
        width="stretch",
    )
    if not include_ref:
        by_model = {row.model: row for row in baseline.headline}
        pers = by_model["persistence"].macro_mase.mean
        snaive = by_model["seasonal-naive"].macro_mase.mean
        st.caption(
            "Reference baselines omitted from chart: "
            f"persistence = {pers:.4f}, seasonal-naive = {snaive:.4f}."
        )
    st.caption(
        "Source: docs/results/baseline_benchmark.md — Headline Results & Evaluation Run Details."
    )

    st.subheader("Per-Tier Explorer")
    col_t, col_m = st.columns(2)
    tier = col_t.selectbox(
        "Tier",
        options=["core", "extended", "sparse"],
        index=0,
        key="baselines_tier",
    )
    metric = col_m.selectbox(
        "Metric",
        options=["Macro-MAE", "Pooled RMSE", "Pooled WAPE (%)", "Macro-MASE"],
        index=3,
        key="baselines_metric",
    )
    if tier in {"sparse", "extended"} and metric == "Macro-MASE":
        st.warning(
            "Macro-MASE in this tier is concentrated in a few series; "
            "read it together with the Statistics page."
        )
    st.plotly_chart(
        build_tier_metric_chart(baseline, tier=tier, metric=metric),
        width="stretch",
    )
    st.caption("Source: docs/results/baseline_benchmark.md — Per-Tier Results.")

    st.subheader("Compute & Reproducibility (Timing Session)")
    st.caption(
        "Fit wall times are indicative only: timing noise on a laptop, not a result (D-025)."
    )
    st.dataframe(compute_dataframe(baseline), width="stretch", hide_index=True)
    if any(row.counters_footnoted for row in baseline.compute):
        st.caption(
            "* LightGBM steps are boosting rounds and samples = rows x rounds; "
            "LightGBM counters are NOT comparable with the MLP family (D-023, D-024). "
            "Only fit wall time is comparable across families."
        )

    ratios = compute_within_family_ratios(baseline)
    st.markdown("**Within-Family MLP Compute Ratios (computed from logged counters)**")
    ratio_df = pd.DataFrame(
        [
            {
                "Comparison": r.comparison,
                "Optimizer Steps (a / b)": f"{r.steps_formula} = {r.steps_ratio:.2f}x",
                "Train Samples (a / b)": f"{r.samples_formula} = {r.samples_ratio:.2f}x",
            }
            for r in ratios
        ]
    )
    st.dataframe(ratio_df, width="stretch", hide_index=True)

    st.subheader("LightGBM Warm-Up Selection (M8a)")
    sel_df = lightgbm_selection_dataframe(baseline)
    st.dataframe(
        sel_df.style.apply(_highlight_selection_row, axis=1),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "validation on warm-up ticks only; not comparable with the headline evaluation numbers"
    )

    with st.expander("All 22 evaluation runs"):
        runs_df = pd.DataFrame(
            [
                {
                    "Model": r.model,
                    "Seed": r.seed,
                    "Run ID": r.run_id,
                    "Core Macro-MASE": f"{r.core_macro_mase:.4f}",
                }
                for r in baseline.runs
            ]
        )
        st.dataframe(runs_df, width="stretch", hide_index=True)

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
        ]
    )
