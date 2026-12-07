"""Pure Plotly figure builders shared by Stage I dashboard pages."""

from __future__ import annotations

import plotly.graph_objects as go

from driftcl.dashboard.evidence import (
    BaselineBenchmarkReport,
    BootstrapDiffRow,
    ForecastAnalysisReport,
    MetricEstimate,
    PerTierMetricRow,
)
from driftcl.dashboard.theme import MODEL_COLORS, apply_projector_theme

_REFERENCE_MODELS = frozenset({"persistence", "seasonal-naive"})

_TIER_METRIC_SPEC: dict[str, tuple[str, str]] = {
    "Macro-MAE": ("per_tier_macro_mae", "Macro-MAE (demand units/day)"),
    "Pooled RMSE": ("per_tier_pooled_rmse", "Pooled RMSE (demand units/day)"),
    "Pooled WAPE (%)": ("per_tier_pooled_wape_pct", "Pooled WAPE (%)"),
    "Macro-MASE": ("per_tier_macro_mase", "Macro-MASE (unitless ratio vs seasonal-naive)"),
}


def build_core_mase_dot_plot(
    baseline: BaselineBenchmarkReport,
    *,
    include_reference: bool = False,
) -> go.Figure:
    """Build per-seed dot plot plus mean +/- std for core-tier Macro-MASE."""
    headline_rows = [
        row for row in baseline.headline if include_reference or row.model not in _REFERENCE_MODELS
    ]
    runs_by_model: dict[str, list[tuple[int, float]]] = {}
    for run in baseline.runs:
        runs_by_model.setdefault(run.model, []).append((run.seed, run.core_macro_mase))

    fig = go.Figure()
    for row in headline_rows:
        color = MODEL_COLORS.get(row.model, "#374151")
        seed_points = runs_by_model.get(row.model, [])
        if seed_points:
            fig.add_trace(
                go.Scatter(
                    x=[row.model for _ in seed_points],
                    y=[val for _, val in seed_points],
                    mode="markers",
                    name=f"{row.model} (seeds)",
                    legendgroup=row.model,
                    showlegend=False,
                    marker={"color": color, "size": 9, "opacity": 0.65},
                    customdata=[[seed] for seed, _ in seed_points],
                    hovertemplate=(
                        f"{row.model} | seed=%{{customdata[0]}}<br>"
                        "Core Macro-MASE: %{y:.4f}<extra></extra>"
                    ),
                )
            )

        std_val = row.macro_mase.std
        fig.add_trace(
            go.Scatter(
                x=[row.model],
                y=[row.macro_mase.mean],
                mode="markers",
                name=row.model,
                legendgroup=row.model,
                showlegend=True,
                marker={
                    "color": color,
                    "size": 14,
                    "symbol": "diamond",
                    "line": {"color": "#111827", "width": 1.2},
                },
                error_y={
                    "type": "data",
                    "array": [std_val if std_val is not None else 0.0],
                    "visible": std_val is not None,
                    "thickness": 2.0,
                    "width": 6,
                    "color": color,
                },
                customdata=[[std_val if std_val is not None else 0.0, row.n_runs]],
                hovertemplate=(
                    f"{row.model} (n=%{{customdata[1]}})<br>"
                    "Mean Macro-MASE: %{y:.4f}<br>"
                    + (
                        "Std (ddof=1): %{customdata[0]:.4f}"
                        if std_val is not None
                        else "Single run"
                    )
                    + "<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title="Model")
    fig.update_yaxes(title="Core Macro-MASE (unitless ratio vs seasonal-naive)")
    return apply_projector_theme(
        fig,
        title=(
            "Core Tier Macro-MASE by Model (Per-Seed Runs & Mean ± Std)"
            "<br><sup>Lower is better; axis does not start at 0</sup>"
        ),
        height=440,
    )


def build_tier_metric_chart(
    baseline: BaselineBenchmarkReport,
    *,
    tier: str,
    metric: str,
) -> go.Figure:
    """Build per-tier bar chart with +/- std error bars from BaselineBenchmarkReport."""
    if metric not in _TIER_METRIC_SPEC:
        raise ValueError(f"Unsupported metric {metric!r}")
    if tier not in {"core", "extended", "sparse"}:
        raise ValueError(f"Unsupported tier {tier!r}")

    attr_name, y_label = _TIER_METRIC_SPEC[metric]
    rows: tuple[PerTierMetricRow, ...] = getattr(baseline, attr_name)
    estimates: list[MetricEstimate] = [getattr(row, tier) for row in rows]
    models = [row.model for row in rows]
    means = [est.mean for est in estimates]
    stds = [est.std if est.std is not None else 0.0 for est in estimates]
    colors = [MODEL_COLORS.get(m, "#374151") for m in models]

    decimals = 4 if metric == "Macro-MASE" else 2
    custom = [
        [f"{est.std:.{decimals}f}" if est.std is not None else "N/A (1 run)"] for est in estimates
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=models,
                y=means,
                marker_color=colors,
                error_y={
                    "type": "data",
                    "array": stds,
                    "visible": True,
                    "thickness": 2.0,
                    "width": 6,
                    "color": "#111827",
                },
                customdata=custom,
                hovertemplate=(
                    f"%{{x}} ({tier})<br>"
                    f"{metric}: %{{y:.{decimals}f}}<br>"
                    "Std (ddof=1): %{customdata[0]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Model")
    fig.update_yaxes(title=y_label, rangemode="tozero")
    return apply_projector_theme(
        fig,
        title=f"{metric} by Model — {tier} tier<br><sup>Lower is better</sup>",
        height=430,
    )


def _select_ci(row: BootstrapDiffRow, block_length: int) -> tuple[float, float]:
    if block_length == 20:
        return row.ci_l20
    if block_length == 5:
        return row.ci_l5
    if block_length == 60:
        return row.ci_l60
    raise ValueError(f"Unsupported block length {block_length!r}")


def build_bootstrap_forest_plot(
    forecast: ForecastAnalysisReport,
    *,
    metric: str,
    tier: str,
    block_length: int = 20,
) -> go.Figure:
    """Build forest plot of paired bootstrap differences with 95% CIs at block length L."""
    if metric not in {"macro_mase", "macro_mae"}:
        raise ValueError(f"Unsupported bootstrap metric {metric!r}")
    if tier not in {"core", "extended", "sparse"}:
        raise ValueError(f"Unsupported tier {tier!r}")

    rows = [row for row in forecast.bootstrap if row.metric == metric and row.tier == tier]
    ordered = list(reversed(rows))

    metric_title = "Macro-MASE" if metric == "macro_mase" else "Macro-MAE"
    x_label = (
        "Macro-MASE Difference (A minus B, unitless ratio)"
        if metric == "macro_mase"
        else "Macro-MAE Difference (A minus B, demand units/day)"
    )

    label_styles = {
        "distinguishable": "#0072B2",
        "not distinguishable": "#D55E00",
        "not distinguishable (sign flips across L)": "#CC79A7",
    }

    fig = go.Figure()
    seen_labels: list[str] = []
    for row in ordered:
        if row.label not in seen_labels:
            seen_labels.append(row.label)

    for label in seen_labels:
        group = [r for r in ordered if r.label == label]
        cis = [_select_ci(r, block_length) for r in group]
        fig.add_trace(
            go.Scatter(
                x=[r.point_diff for r in group],
                y=[r.pair for r in group],
                mode="markers",
                name=label,
                marker={"color": label_styles.get(label, "#374151"), "size": 11},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [hi - r.point_diff for r, (_, hi) in zip(group, cis, strict=True)],
                    "arrayminus": [
                        r.point_diff - lo for r, (lo, _) in zip(group, cis, strict=True)
                    ],
                    "thickness": 2.2,
                    "width": 6,
                },
                customdata=[[lo, hi] for lo, hi in cis],
                hovertemplate=(
                    "%{y}<br>"
                    "Point diff: %{x:.4f}<br>"
                    f"95% CI (L={block_length}): "
                    "[%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>"
                    f"Label: {label}<extra></extra>"
                ),
            )
        )

    fig.add_vline(x=0.0, line_dash="dash", line_color="#374151", line_width=1.5)
    fig.update_xaxes(title=x_label)
    fig.update_yaxes(title="Pair (A vs B)")
    return apply_projector_theme(
        fig,
        title=(
            f"Paired Block Bootstrap {metric_title} Differences — {tier} tier (L={block_length})"
            "<br><sup>A minus B; a negative value means A has the lower error. "
            "Intervals are descriptive and uncorrected for multiplicity. "
            "(axis does not start at 0)</sup>"
        ),
        height=430,
    )


def build_over_time_chart(
    forecast: ForecastAnalysisReport,
    *,
    tier: str,
) -> go.Figure:
    """Build calendar-year Macro-MASE line chart for the selected tier."""
    if tier not in {"core", "extended", "sparse"}:
        raise ValueError(f"Unsupported tier {tier!r}")

    rows = [row for row in forecast.over_time if row.tier == tier]
    models_in_order: list[str] = []
    for row in rows:
        if row.model not in models_in_order:
            models_in_order.append(row.model)

    fig = go.Figure()
    for model in models_in_order:
        model_rows = sorted((r for r in rows if r.model == model), key=lambda r: r.year)
        color = MODEL_COLORS.get(model, "#374151")
        fig.add_trace(
            go.Scatter(
                x=[r.year for r in model_rows],
                y=[r.macro_mase for r in model_rows],
                mode="lines+markers",
                name=model,
                line={"color": color, "width": 2.5},
                marker={"color": color, "size": 9},
                customdata=[[r.n_included, r.diff_to_static] for r in model_rows],
                hovertemplate=(
                    f"{model} (%{{x}})<br>"
                    "Macro-MASE: %{y:.4f}<br>"
                    "Diff to static: %{customdata[1]:+.4f}<br>"
                    "N included: %{customdata[0]}<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title="Calendar Year (ticks 2013–2016)", dtick=1)
    fig.update_yaxes(title="Macro-MASE (unitless ratio vs seasonal-naive)")
    return apply_projector_theme(
        fig,
        title=(
            f"Calendar-Year Macro-MASE Over Time — {tier} tier"
            "<br><sup>Descriptive only; axis does not start at 0</sup>"
        ),
        height=430,
    )
