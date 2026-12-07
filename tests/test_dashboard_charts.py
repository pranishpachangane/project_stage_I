"""Chart-data fidelity and in-memory mutation tests for Stage I Plotly figures."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import plotly.graph_objects as go
import pytest

from driftcl.dashboard.charts import (
    build_bootstrap_forest_plot,
    build_core_mase_dot_plot,
    build_over_time_chart,
    build_tier_metric_chart,
)
from driftcl.dashboard.evidence import load_baseline_benchmark, load_forecast_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "docs" / "results" / "baseline_benchmark.md"
FORECAST_PATH = REPO_ROOT / "docs" / "results" / "forecast_analysis.md"


def _traces(fig: go.Figure) -> tuple[Any, ...]:
    return cast(tuple[Any, ...], fig.data)


def _layout(fig: go.Figure) -> Any:
    return cast(Any, fig.layout)


def test_core_mase_dot_plot_fidelity_and_mutation() -> None:
    baseline = load_baseline_benchmark(BASELINE_PATH)
    fig = build_core_mase_dot_plot(baseline, include_reference=False)
    traces = _traces(fig)
    layout = _layout(fig)

    mean_traces = {t.name: t for t in traces if t.showlegend is True}
    assert "persistence" not in mean_traces
    assert "seasonal-naive" not in mean_traces
    assert list(mean_traces["full-retrain"].y) == [0.9171]
    assert list(mean_traces["full-retrain"].error_y.array) == [0.0008]
    assert list(mean_traces["static"].y) == [0.9466]
    assert list(mean_traces["static"].error_y.array) == [0.0015]
    assert "axis does not start at 0" in str(layout.title.text).lower()
    assert layout.xaxis.tickfont.size >= 14
    assert layout.legend.font.size >= 14

    seed_traces = {t.name: t for t in traces if t.showlegend is False}
    expected_full_seeds = [r.core_macro_mase for r in baseline.runs if r.model == "full-retrain"]
    assert list(seed_traces["full-retrain (seeds)"].y) == expected_full_seeds

    mutated_headline = tuple(
        replace(r, macro_mase=replace(r.macro_mase, mean=1.1234))
        if r.model == "full-retrain"
        else r
        for r in baseline.headline
    )
    fig_mut = build_core_mase_dot_plot(
        replace(baseline, headline=mutated_headline), include_reference=False
    )
    mut_means = {t.name: t for t in _traces(fig_mut) if t.showlegend is True}
    assert list(mut_means["full-retrain"].y) == [1.1234]


def test_tier_metric_chart_fidelity_and_mutation() -> None:
    baseline = load_baseline_benchmark(BASELINE_PATH)
    fig = build_tier_metric_chart(baseline, tier="core", metric="Macro-MASE")
    bar = _traces(fig)[0]
    models = list(bar.x)
    ys = dict(zip(models, list(bar.y), strict=True))
    errs = dict(zip(models, list(bar.error_y.array), strict=True))

    assert ys["full-retrain"] == 0.9171
    assert errs["full-retrain"] == 0.0008
    assert ys["lightgbm"] == 0.9256
    assert errs["lightgbm"] == 0.0004
    assert ys["persistence"] == 1.3785
    assert errs["persistence"] == 0.0

    mutated_rows = tuple(
        replace(r, core=replace(r.core, mean=0.5555)) if r.model == "lightgbm" else r
        for r in baseline.per_tier_macro_mase
    )
    fig_mut = build_tier_metric_chart(
        replace(baseline, per_tier_macro_mase=mutated_rows),
        tier="core",
        metric="Macro-MASE",
    )
    mut_bar = _traces(fig_mut)[0]
    mut_ys = dict(zip(list(mut_bar.x), list(mut_bar.y), strict=True))
    assert mut_ys["lightgbm"] == 0.5555


def test_bootstrap_forest_plot_fidelity_and_mutation() -> None:
    forecast = load_forecast_analysis(FORECAST_PATH)
    fig = build_bootstrap_forest_plot(forecast, metric="macro_mase", tier="core", block_length=20)
    assert "axis does not start at 0" in str(_layout(fig).title.text).lower()

    plotted: dict[str, tuple[float, float, float]] = {}
    for trace in _traces(fig):
        xs = list(trace.x)
        ys = list(trace.y)
        arr_hi = list(trace.error_x.array)
        arr_lo = list(trace.error_x.arrayminus)
        for x_val, y_val, d_hi, d_lo in zip(xs, ys, arr_hi, arr_lo, strict=True):
            plotted[str(y_val)] = (float(x_val), float(x_val - d_lo), float(x_val + d_hi))

    assert plotted["full-retrain vs static"][0] == -0.0294
    assert plotted["full-retrain vs static"][1] == pytest.approx(-0.0351, abs=1e-9)
    assert plotted["full-retrain vs static"][2] == pytest.approx(-0.0239, abs=1e-9)
    assert plotted["lightgbm vs naive-retrain"][0] == 0.0006
    assert plotted["lightgbm vs naive-retrain"][1] == pytest.approx(-0.0042, abs=1e-9)
    assert plotted["lightgbm vs naive-retrain"][2] == pytest.approx(0.0070, abs=1e-9)

    mutated_boot = tuple(
        replace(r, point_diff=0.4242)
        if r.metric == "macro_mase" and r.tier == "core" and r.pair == "lightgbm vs naive-retrain"
        else r
        for r in forecast.bootstrap
    )
    fig_mut = build_bootstrap_forest_plot(
        replace(forecast, bootstrap=mutated_boot),
        metric="macro_mase",
        tier="core",
        block_length=20,
    )
    mut_x = next(
        float(x_val)
        for trace in _traces(fig_mut)
        for x_val, y_val in zip(trace.x, trace.y, strict=True)
        if y_val == "lightgbm vs naive-retrain"
    )
    assert mut_x == 0.4242


def test_over_time_chart_fidelity_and_mutation() -> None:
    forecast = load_forecast_analysis(FORECAST_PATH)
    fig = build_over_time_chart(forecast, tier="core")
    traces = {t.name: t for t in _traces(fig)}

    assert list(traces["full-retrain"].x) == [2013, 2014, 2015, 2016]
    assert list(traces["full-retrain"].y) == [0.8722, 0.9207, 1.0121, 0.8635]
    assert list(traces["static"].y) == [0.8795, 0.9471, 1.0368, 0.9228]
    assert "axis does not start at 0" in str(_layout(fig).title.text).lower()

    mutated_ot = tuple(
        replace(r, macro_mase=1.9999)
        if r.tier == "core" and r.model == "static" and r.year == 2016
        else r
        for r in forecast.over_time
    )
    fig_mut = build_over_time_chart(replace(forecast, over_time=mutated_ot), tier="core")
    mut_traces = {t.name: t for t in _traces(fig_mut)}
    assert list(mut_traces["static"].y)[-1] == 1.9999
