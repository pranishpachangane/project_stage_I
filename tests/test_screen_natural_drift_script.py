from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from scripts.screen_natural_drift import (
    main,
    run_check,
    run_screening,
)

from driftcl.config import load_config
from driftcl.data.series import SERIES_ARROW_SCHEMA, SERIES_META_ARROW_SCHEMA
from driftcl.drift.screening import (
    D030_BLOCK_LENGTH,
    D030_LAST_TICK,
    D030_N_BLOCKS,
    CountSummary,
    screen_series,
)


@dataclass(frozen=True)
class _Fixture:
    config_path: Path
    processed_dir: Path
    series_sha256: str
    meta_sha256: str
    series_df: pd.DataFrame
    meta_df: pd.DataFrame
    expected_return_all: int
    expected_return_eligible: int


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _make_config_copy(tmp_path: Path, processed_dir: Path) -> Path:
    cfg = load_config()
    raw = {
        "seed": cfg.seed,
        "paths": {
            "raw_dir": str(cfg.paths.raw_dir),
            "processed_dir": str(processed_dir),
            "mlflow_uri": cfg.paths.mlflow_uri,
        },
        "data": {
            "granularity": cfg.data.granularity,
            "window_start": cfg.data.window_start,
            "window_end": cfg.data.window_end,
            "tier_threshold_core": cfg.data.tier_threshold_core,
            "tier_threshold_extended": cfg.data.tier_threshold_extended,
            "undated_flag_share": cfg.data.undated_flag_share,
        },
        "evaluation": {
            "min_history_days": cfg.evaluation.min_history_days,
            "min_eval_days": cfg.evaluation.min_eval_days,
            "mase_seasonal_period": cfg.evaluation.mase_seasonal_period,
            "mase_warmup_days": cfg.evaluation.mase_warmup_days,
            "eval_start_tick": cfg.evaluation.eval_start_tick,
            "d013_trailing_zero_days": cfg.evaluation.d013_trailing_zero_days,
        },
    }
    cfg_path = tmp_path / "project.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return cfg_path


def _build_synthetic_fixture(tmp_path: Path) -> _Fixture:
    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    n_axis = len(axis)
    first_screened = cfg.evaluation.eval_start_tick
    rng = np.random.default_rng(98765)

    series_specs: list[tuple[str, str, str, int, np.ndarray]] = []

    # 1. Core eligible series with large upward step at block 100 (tick 261 + 500 = 761)
    d_step = rng.integers(80, 120, size=n_axis, dtype=np.int64)
    d_step[first_screened + 100 * D030_BLOCK_LENGTH :] += 2000
    series_specs.append(("Category_001", "Whse_A", "core", 0, d_step))

    # 2. Core eligible flat series with small noise (no change points)
    d_flat = rng.integers(95, 105, size=n_axis, dtype=np.int64)
    series_specs.append(("Category_002", "Whse_A", "core", 0, d_flat))

    # 3. Core eligible series with downward step + 1 return day inside screened window
    #    and 1 return day in warm-up (before first_screened)
    d_down = rng.integers(1800, 2200, size=n_axis, dtype=np.int64)
    d_down[first_screened + 80 * D030_BLOCK_LENGTH :] = rng.integers(
        80, 120, size=n_axis - (first_screened + 80 * D030_BLOCK_LENGTH), dtype=np.int64
    )
    series_specs.append(("Category_003", "Whse_A", "core", 0, d_down))

    # 4. Extended all-zero series (degenerate)
    d_zero = np.zeros(n_axis, dtype=np.int64)
    series_specs.append(("Category_004", "Whse_J", "extended", 0, d_zero))

    # Boundary series around min_history_days = 60 (with first_screened = 261):
    # tick 200 -> 61 obs (eligible), 201 -> 60 obs (eligible), 202 -> 59 obs (insufficient)
    d_b200 = rng.integers(50, 70, size=n_axis - 200, dtype=np.int64)
    series_specs.append(("Category_005", "Whse_S", "sparse", 200, d_b200))

    d_b201 = rng.integers(50, 70, size=n_axis - 201, dtype=np.int64)
    series_specs.append(("Category_006", "Whse_S", "sparse", 201, d_b201))

    d_b202 = rng.integers(50, 70, size=n_axis - 202, dtype=np.int64)
    series_specs.append(("Category_007", "Whse_S", "sparse", 202, d_b202))

    # 8. Sparse introduction: first record at tick 261, also has 1 return day inside 261..1300
    d_intro = rng.integers(40, 60, size=n_axis - first_screened, dtype=np.int64)
    series_specs.append(("Category_008", "Whse_S", "sparse", first_screened, d_intro))

    # 9. Extended eligible series with no change points
    d_ext = rng.integers(200, 220, size=n_axis, dtype=np.int64)
    series_specs.append(("Category_009", "Whse_J", "extended", 0, d_ext))

    rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    expected_return_all = 0
    expected_return_eligible = 0

    for cat, whse, tier, first_t, dem in series_specs:
        is_eligible = (first_screened - first_t) >= cfg.evaluation.min_history_days
        for offset, val in enumerate(dem):
            t = first_t + offset
            demand_val = int(val)
            net_val = demand_val
            # Return-day window boundary placements (ticks 260, 261, 1300, 1301, 800):
            # - Eligible Category_003 x Whse_A: 260 (out), 261 (in), 1300 (in), 1301 (out)
            # - Introduction Category_008 x Whse_S: 261 (in all, not eligible)
            # - Insufficient-history Category_007 x Whse_S: 800 (in all, not eligible)
            if cat == "Category_003" and t in (260, 261, 1300, 1301):
                demand_val = 0
                net_val = -250
            elif cat == "Category_008" and t == first_screened:
                demand_val = 0
                net_val = -100
            elif cat == "Category_007" and t == 800:
                demand_val = 0
                net_val = -150

            if net_val < 0 and first_screened <= t <= D030_LAST_TICK:
                expected_return_all += 1
                if is_eligible:
                    expected_return_eligible += 1

            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": axis[t],
                    "demand_net": net_val,
                    "demand": demand_val,
                }
            )

        meta_rows.append(
            {
                "category": cat,
                "warehouse": whse,
                "tier": tier,
                "first_date": axis[first_t],
                "last_date": axis[-1],
                "active_days": int((dem > 0).sum()),
                "total_days": int(len(dem)),
                "trailing_zero_days": 0,
                "negative_days": 0,
                "zero_days": int((dem == 0).sum()),
                "undated_rows_dropped": 0,
                "undated_share": 0.0,
                "undated_flag": False,
            }
        )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"

    series_df = pd.DataFrame(rows)
    meta_df = pd.DataFrame(meta_rows)
    pq.write_table(
        pa.Table.from_pandas(series_df, schema=SERIES_ARROW_SCHEMA, preserve_index=False),
        series_path,
    )
    pq.write_table(
        pa.Table.from_pandas(meta_df, schema=SERIES_META_ARROW_SCHEMA, preserve_index=False),
        meta_path,
    )

    cfg_path = _make_config_copy(tmp_path, processed_dir)
    return _Fixture(
        config_path=cfg_path,
        processed_dir=processed_dir,
        series_sha256=_sha256_upper(series_path),
        meta_sha256=_sha256_upper(meta_path),
        series_df=series_df,
        meta_df=meta_df,
        expected_return_all=expected_return_all,
        expected_return_eligible=expected_return_eligible,
    )


def _write_fixture_from_specs(
    tmp_path: Path,
    series_specs: list[tuple[str, str, str, int, np.ndarray]],
) -> _Fixture:
    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []

    for cat, whse, tier, first_t, dem in series_specs:
        for offset, val in enumerate(dem):
            t = first_t + offset
            demand_val = int(val)
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": axis[t],
                    "demand_net": demand_val,
                    "demand": demand_val,
                }
            )
        meta_rows.append(
            {
                "category": cat,
                "warehouse": whse,
                "tier": tier,
                "first_date": axis[first_t],
                "last_date": axis[-1],
                "active_days": int((dem > 0).sum()),
                "total_days": int(len(dem)),
                "trailing_zero_days": 0,
                "negative_days": 0,
                "zero_days": int((dem == 0).sum()),
                "undated_rows_dropped": 0,
                "undated_share": 0.0,
                "undated_flag": False,
            }
        )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"
    series_df = pd.DataFrame(rows)
    meta_df = pd.DataFrame(meta_rows)
    pq.write_table(
        pa.Table.from_pandas(series_df, schema=SERIES_ARROW_SCHEMA, preserve_index=False),
        series_path,
    )
    pq.write_table(
        pa.Table.from_pandas(meta_df, schema=SERIES_META_ARROW_SCHEMA, preserve_index=False),
        meta_path,
    )
    cfg_path = _make_config_copy(tmp_path, processed_dir)
    return _Fixture(
        config_path=cfg_path,
        processed_dir=processed_dir,
        series_sha256=_sha256_upper(series_path),
        meta_sha256=_sha256_upper(meta_path),
        series_df=series_df,
        meta_df=meta_df,
        expected_return_all=0,
        expected_return_eligible=0,
    )


def test_hash_mismatch_and_dirty_and_existing_output_refuse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fx = _build_synthetic_fixture(tmp_path)
    out_path = tmp_path / "out.md"

    # Series hash mismatch -> exit 2, stderr explains mismatch, no file
    rc_hash = main(
        ["--config", str(fx.config_path), "--output", str(out_path)],
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256="0" * 64,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert rc_hash == 2
    assert "series.parquet SHA-256 mismatch" in capsys.readouterr().err
    assert not out_path.exists()

    # Meta hash mismatch -> exit 2, stderr explains mismatch, no file
    rc_meta_hash = main(
        ["--config", str(fx.config_path), "--output", str(out_path)],
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256="0" * 64,
    )
    assert rc_meta_hash == 2
    assert "series_meta.parquet SHA-256 mismatch" in capsys.readouterr().err
    assert not out_path.exists()

    # Dirty tree -> exit 2, no file
    rc_dirty = main(
        ["--config", str(fx.config_path), "--output", str(out_path)],
        git_info=lambda _: ("deadbeef", False),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert rc_dirty == 2
    assert not out_path.exists()

    # Existing output file -> exit 2, file untouched
    out_path.write_text("KEEP ME", encoding="utf-8")
    rc_exists = main(
        ["--config", str(fx.config_path), "--output", str(out_path)],
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert rc_exists == 2
    assert out_path.read_text(encoding="utf-8") == "KEEP ME"


def test_stop_conditions_meta_mismatch_off_axis_and_missing_tick(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fx = _build_synthetic_fixture(tmp_path)

    # 1. first_date mismatch with series_meta -> exit 2
    meta_path = fx.processed_dir / "series_meta.parquet"
    meta_df = pd.read_parquet(meta_path)
    orig_meta_df = meta_df.copy()
    meta_df.loc[meta_df["category"] == "Category_001", "first_date"] = pd.Timestamp("2012-01-03")
    pq.write_table(
        pa.Table.from_pandas(meta_df, schema=SERIES_META_ARROW_SCHEMA, preserve_index=False),
        meta_path,
    )
    rc_meta = main(
        ["--config", str(fx.config_path), "--check-only"],
        expected_series_sha256=_sha256_upper(fx.processed_dir / "series.parquet"),
        expected_meta_sha256=_sha256_upper(meta_path),
    )
    assert rc_meta == 2

    # Restore meta
    pq.write_table(
        pa.Table.from_pandas(orig_meta_df, schema=SERIES_META_ARROW_SCHEMA, preserve_index=False),
        meta_path,
    )

    # 2. Date off the business-day axis (Saturday) -> exit 2 with explicit "not on axis" message
    capsys.readouterr()
    series_path = fx.processed_dir / "series.parquet"
    series_df = pd.read_parquet(series_path)
    bad_axis_df = series_df.copy()
    bad_axis_df.iloc[0, bad_axis_df.columns.get_loc("date")] = pd.Timestamp("2012-01-07")  # Sat
    pq.write_table(
        pa.Table.from_pandas(bad_axis_df, schema=SERIES_ARROW_SCHEMA, preserve_index=False),
        series_path,
    )
    rc_axis = main(
        ["--config", str(fx.config_path), "--check-only"],
        expected_series_sha256=_sha256_upper(series_path),
        expected_meta_sha256=_sha256_upper(meta_path),
    )
    assert rc_axis == 2
    assert "not on axis" in capsys.readouterr().err

    # 3. Eligible series missing a row inside the screened window -> exit 2
    drop_mask = (series_df["category"] == "Category_002") & (
        series_df["date"] == pd.Timestamp("2014-06-02")
    )
    assert int(drop_mask.to_numpy().sum()) == 1
    missing_row_df = series_df.loc[~drop_mask].copy()
    pq.write_table(
        pa.Table.from_pandas(missing_row_df, schema=SERIES_ARROW_SCHEMA, preserve_index=False),
        series_path,
    )
    rc_missing = main(
        ["--config", str(fx.config_path), "--output", str(tmp_path / "missing.md")],
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=_sha256_upper(series_path),
        expected_meta_sha256=_sha256_upper(meta_path),
    )
    assert rc_missing == 2


def test_check_only_and_calibration_only_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _build_synthetic_fixture(tmp_path)

    # --check-only: prints counts, writes no file, does not require clean tree, no "event"/"sigma"
    res = run_check(
        config_path=fx.config_path,
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert res.total_series == 9
    assert res.eligible_series == 7  # 3 core + 2 extended + 2 sparse (ticks 200, 201)
    assert res.insufficient_history_series == 1  # tick 202 (59 obs)
    assert res.introduction_series == 1  # tick 261
    assert res.return_days_all == fx.expected_return_all == 4
    assert res.return_days_eligible == fx.expected_return_eligible == 2

    rc_chk = main(
        ["--config", str(fx.config_path), "--check-only"],
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert rc_chk == 0
    captured_chk = capsys.readouterr()
    assert "total_series: 9" in captured_chk.out
    assert "eligible: 7" in captured_chk.out
    assert "introduction: 1" in captured_chk.out
    assert "insufficient_history: 1" in captured_chk.out
    assert "event" not in captured_chk.out.lower()
    assert "sigma" not in captured_chk.out.lower()

    # Cross-check per-tier counts against fixture metadata and hand-computed literals:
    # core: 3 eligible (Cat_001, 002, 003); extended: 2 eligible (Cat_004, 009);
    # sparse: 2 eligible (200, 201), 1 insuff (202), 1 intro (261)
    cfg = load_config(fx.config_path)
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    date_to_tick = {pd.Timestamp(ts): idx for idx, ts in enumerate(axis)}
    tier_counts: dict[str, dict[str, int]] = {
        "core": {"eligible": 0, "introduction": 0, "insufficient_history": 0},
        "extended": {"eligible": 0, "introduction": 0, "insufficient_history": 0},
        "sparse": {"eligible": 0, "introduction": 0, "insufficient_history": 0},
    }
    for tier, f_date in zip(fx.meta_df["tier"], fx.meta_df["first_date"], strict=True):
        first_t = date_to_tick[pd.Timestamp(f_date)]
        if first_t >= cfg.evaluation.eval_start_tick:
            tier_counts[str(tier)]["introduction"] += 1
        elif cfg.evaluation.eval_start_tick - first_t < cfg.evaluation.min_history_days:
            tier_counts[str(tier)]["insufficient_history"] += 1
        else:
            tier_counts[str(tier)]["eligible"] += 1

    expected_tier_literals = {
        "core": {"eligible": 3, "introduction": 0, "insufficient_history": 0},
        "extended": {"eligible": 2, "introduction": 0, "insufficient_history": 0},
        "sparse": {"eligible": 2, "introduction": 1, "insufficient_history": 1},
    }
    assert tier_counts == expected_tier_literals
    for tier, counts in expected_tier_literals.items():
        expected_line = (
            f"  {tier}: eligible={counts['eligible']}, "
            f"introduction={counts['introduction']}, "
            f"insufficient_history={counts['insufficient_history']}"
        )
        assert expected_line in captured_chk.out.splitlines()

    # --calibration-only: reads no data file (missing processed dir), exits 0
    import scripts.screen_natural_drift as script_mod

    orig_run_cal = script_mod.run_calibration
    monkeypatch.setattr(script_mod, "run_calibration", lambda: orig_run_cal(replicates=5))
    missing_dir = tmp_path / "does_not_exist"
    rc_cal = main(["--calibration-only", "--processed-dir", str(missing_dir)])
    assert rc_cal == 0
    captured_cal = capsys.readouterr()
    assert "iid_null" in captured_cal.out
    assert "Coach Reference (%)" in captured_cal.out


def test_full_screening_run_report_invariants_and_determinism(tmp_path: Path) -> None:
    fx = _build_synthetic_fixture(tmp_path)
    out1 = tmp_path / "report1.md"
    out2 = tmp_path / "report2.md"

    outcome1 = run_screening(
        config_path=fx.config_path,
        output_path=out1,
        git_info=lambda _: ("abc1234", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
        calibration_replicates=10,
        command_line="scripts/screen_natural_drift.py",
    )
    run_screening(
        config_path=fx.config_path,
        output_path=out2,
        git_info=lambda _: ("abc1234", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
        calibration_replicates=10,
        command_line="scripts/screen_natural_drift.py",
    )

    assert out1.is_file()
    raw_bytes = out1.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert text.isascii()
    assert raw_bytes == out2.read_bytes()

    # Check all 12 section headings exist in order
    expected_headings = [
        "# Natural-Drift Screening Report",
        "## 2. Provenance",
        "## 3. Parameters",
        "## 4. Data Accounting",
        "## 5. Outcome",
        "## 6. Change Points",
        "## 7. Natural Drift Segments",
        "## 8. Screened Series With No Change Point",
        "## 9. Return Days",
        "## 10. Synthetic Calibration",
        "## 11. Limitations",
        "## 12. Exploratory",
    ]
    positions = [text.index(h) for h in expected_headings]
    assert positions == sorted(positions)

    # Parse sections 4 (Not Screened), 6 (Change Points), and 8 (No CP) to verify exact partition
    sec4_part = text.split("### Not Screened Series")[1].split("## 5. Outcome")[0]
    sec6_part = text.split("## 6. Change Points")[1].split("## 7. Natural Drift Segments")[0]
    sec8_part = text.split("## 8. Screened Series With No Change Point")[1].split(
        "## 9. Return Days"
    )[0]

    sec4_series = re.findall(r"^\|\s*(Category_\d+ x Whse_[A-Z])\s*\|", sec4_part, flags=re.M)
    sec6_rows = re.findall(
        r"^\|\s*(Category_\d+ x Whse_[A-Z])\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|"
        r"\s*[^|]+\|\s*[+-]1\s*\|\s*[^|]+\|\s*[^|]+\|\s*(True|False)\s*\|\s*(True|False)\s*\|"
        r"\s*(True|False)\s*\|",
        sec6_part,
        flags=re.M,
    )
    sec6_series = {row[0] for row in sec6_rows}
    sec8_series = re.findall(r"^- (Category_\d+ x Whse_[A-Z])$", sec8_part, flags=re.M)

    assert len(sec4_series) == len(set(sec4_series)) == 3  # 1 degenerate + 1 insuff + 1 intro
    assert len(sec8_series) == len(set(sec8_series))
    sec4_set = set(sec4_series)
    sec8_set = set(sec8_series)
    assert not (sec4_set & sec6_series)
    assert not (sec4_set & sec8_set)
    assert not (sec6_series & sec8_set)
    assert len(sec4_set | sec6_series | sec8_set) == 9

    # Independent recount of N_qual and N_strong from section 6 table
    recounted_qual = sum(1 for row in sec6_rows if row[4] == "True" and row[6] == "False")
    recounted_strong = sum(
        1 for row in sec6_rows if row[4] == "True" and row[5] == "True" and row[6] == "False"
    )
    assert recounted_qual == outcome1.counts_by_tier["all"].n_qual
    assert recounted_strong == outcome1.counts_by_tier["all"].n_strong
    assert recounted_qual >= 2  # Category_001 and Category_003 have clear steps

    # Check D-020 6 statement matches N_qual
    if recounted_qual < 5:
        assert f"N_qual = {recounted_qual}; the floor of 5 is not met" in text
    else:
        assert f"N_qual = {recounted_qual}; the floor of 5 is met" in text

    # Return-day counts match fixture recount
    assert (
        f"All series in screened window (261..{D030_LAST_TICK}): {fx.expected_return_all}" in text
    )
    assert (
        f"Eligible series in screened window (261..{D030_LAST_TICK}): {fx.expected_return_eligible}"
    ) in text
    assert f"D030_N_BLOCKS`: {D030_N_BLOCKS}" in text
    assert "| Category_007 x Whse_S | sparse |" in sec4_part
    assert "| 59 | insufficient_history |" in sec4_part
    assert "| Category_008 x Whse_S | sparse |" in sec4_part
    assert "| 0 | introduction |" in sec4_part
    assert "Category_006 x Whse_S" in sec8_set


def test_return_day_window_boundaries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fx = _build_synthetic_fixture(tmp_path)
    cfg = load_config(fx.config_path)
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    date_to_tick = {pd.Timestamp(ts): idx for idx, ts in enumerate(axis)}

    eligible_series: set[tuple[str, str]] = set()
    for cat, whse, f_date in zip(
        fx.meta_df["category"],
        fx.meta_df["warehouse"],
        fx.meta_df["first_date"],
        strict=True,
    ):
        first_t = date_to_tick[pd.Timestamp(f_date)]
        if (261 - first_t) >= cfg.evaluation.min_history_days:
            eligible_series.add((str(cat), str(whse)))

    loop_all = 0
    loop_eligible = 0
    for cat, whse, s_date, net_val in zip(
        fx.series_df["category"],
        fx.series_df["warehouse"],
        fx.series_df["date"],
        fx.series_df["demand_net"],
        strict=True,
    ):
        t = date_to_tick[pd.Timestamp(s_date)]
        if int(net_val) < 0 and 261 <= t <= 1300:
            loop_all += 1
            if (str(cat), str(whse)) in eligible_series:
                loop_eligible += 1

    # Hand-computed literal counts:
    # Eligible Category_003: ticks 261 and 1300 counted (260 and 1301 excluded) -> 2
    # All series: 2 (eligible) + 1 (Category_008 intro tick 261) + 1 (Category_007 insuff tick 800)
    expected_eligible_literal = 2
    expected_all_literal = 4
    assert loop_eligible == expected_eligible_literal
    assert loop_all == expected_all_literal

    check_res = run_check(
        config_path=fx.config_path,
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert check_res.return_days_all == loop_all
    assert check_res.return_days_eligible == loop_eligible

    out_path = tmp_path / "return_bounds.md"
    screen_outcome = run_screening(
        config_path=fx.config_path,
        output_path=out_path,
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
        calibration_replicates=5,
        command_line="scripts/screen_natural_drift.py",
    )
    assert screen_outcome.check_result.return_days_all == loop_all
    assert screen_outcome.check_result.return_days_eligible == loop_eligible

    rc = main(
        ["--config", str(fx.config_path), "--check-only"],
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert f"return_days_all: {expected_all_literal}" in out_text
    assert f"return_days_eligible: {expected_eligible_literal}" in out_text


def test_mutually_exclusive_modes_refuse(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--check-only", "--calibration-only"])
    assert rc == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_d020_floor_outcome_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.screen_natural_drift as script_mod

    cfg = load_config()
    n_axis = len(pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B"))
    rng = np.random.default_rng(111)
    d_flat = rng.integers(90, 110, size=n_axis, dtype=np.int64)
    fx = _write_fixture_from_specs(tmp_path, [("Category_001", "Whse_A", "core", 0, d_flat)])

    for n_qual_val in (4, 5, 6):

        def _fake_summarize(
            screens_with_tiers: object,
            *,
            tiers: tuple[str, ...] = ("core",),
            _nq: int = n_qual_val,
        ) -> dict[str, CountSummary]:
            del screens_with_tiers
            out = {"all": CountSummary(n_qual=_nq, n_strong=1)}
            for tier in tiers:
                out[tier] = CountSummary(n_qual=_nq, n_strong=1)
            return out

        monkeypatch.setattr(script_mod, "summarize_counts", _fake_summarize)
        outcome = run_screening(
            config_path=fx.config_path,
            output_path=tmp_path / f"floor_{n_qual_val}.md",
            git_info=lambda _: ("deadbeef", True),
            expected_series_sha256=fx.series_sha256,
            expected_meta_sha256=fx.meta_sha256,
            calibration_replicates=2,
            command_line="scripts/screen_natural_drift.py",
        )
        if n_qual_val == 4:
            assert "the floor of 5 is not met" in outcome.markdown
            assert "controlled injection on real series is primary" in outcome.markdown
        else:
            assert "the floor of 5 is met" in outcome.markdown
            assert "natural drift is the primary evaluation population" in outcome.markdown


def test_tick_date_and_segment_arithmetic(tmp_path: Path) -> None:
    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    n_axis = len(axis)
    first_screened = cfg.evaluation.eval_start_tick
    rng = np.random.default_rng(321)

    # Two-step series: up at block 60, back down at block 140 -> segments end at next CP and at 1300
    d_two = rng.integers(95, 105, size=n_axis, dtype=np.int64)
    d_two[first_screened + 60 * D030_BLOCK_LENGTH : first_screened + 140 * D030_BLOCK_LENGTH] += (
        2000
    )

    # Single-step series: segment ends at tick 1300
    d_one = rng.integers(95, 105, size=n_axis, dtype=np.int64)
    d_one[first_screened + 100 * D030_BLOCK_LENGTH :] += 2000

    specs = [
        ("Category_010", "Whse_A", "core", 0, d_two),
        ("Category_011", "Whse_A", "core", 0, d_one),
    ]
    fx = _write_fixture_from_specs(tmp_path, specs)
    outcome = run_screening(
        config_path=fx.config_path,
        output_path=tmp_path / "arith.md",
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
        calibration_replicates=2,
        command_line="scripts/screen_natural_drift.py",
    )

    expected_cps: list[tuple[str, int, int, str]] = []
    expected_segs: list[tuple[str, int, int, int]] = []
    for cat, whse, _, _, dem in specs:
        label = f"{cat} x {whse}"
        x_vals = []
        for j in range(D030_N_BLOCKS):
            start = first_screened + j * D030_BLOCK_LENGTH
            block_sum = sum(int(dem[start + k]) for k in range(D030_BLOCK_LENGTH))
            x_vals.append(math.log1p(block_sum))
        scr = screen_series(np.array(x_vals, dtype=np.float64))
        assert scr is not None
        for ev in scr.events:
            cp_tick = first_screened + D030_BLOCK_LENGTH * ev.block
            dr = (
                f"{cast(pd.Timestamp, axis[cp_tick]).strftime('%Y-%m-%d')}.."
                f"{cast(pd.Timestamp, axis[cp_tick + D030_BLOCK_LENGTH - 1]).strftime('%Y-%m-%d')}"
            )
            expected_cps.append((label, ev.block, cp_tick, dr))
            if ev.qualifying and not ev.recurrent:
                end_tick = first_screened + D030_BLOCK_LENGTH * ev.segment_end_block - 1
                length = end_tick - cp_tick + 1
                expected_segs.append((label, cp_tick, end_tick, length))

    actual_cps = [(r.series_label, r.block, r.tick, r.date_range) for r in outcome.change_points]
    actual_segs = [(r.series_label, r.start_tick, r.end_tick, r.length) for r in outcome.segments]
    assert actual_cps == expected_cps
    assert actual_segs == expected_segs

    # Explicitly pin both segment-end cases: before 1300 (next CP) and exactly 1300
    two_segs = [s for s in expected_segs if s[0] == "Category_010 x Whse_A"]
    one_segs = [s for s in expected_segs if s[0] == "Category_011 x Whse_A"]
    assert len(two_segs) == 2
    assert two_segs[0][2] < D030_LAST_TICK
    assert two_segs[1][2] == D030_LAST_TICK
    assert len(one_segs) == 1
    assert one_segs[0][2] == D030_LAST_TICK

    for label, block, tick, dr in expected_cps:
        assert f"| {label} | core | {block} | {tick} | {dr} |" in outcome.markdown
    for label, start_t, end_t, length in expected_segs:
        assert f"| {label} | core | {start_t} | {end_t} | {length} |" in outcome.markdown


def test_recurrent_events_excluded_from_segments_and_counts(tmp_path: Path) -> None:
    cfg = load_config()
    axis = pd.date_range(cfg.data.axis_start, cfg.data.axis_end, freq="B")
    n_axis = len(axis)
    first_screened = cfg.evaluation.eval_start_tick
    rng = np.random.default_rng(42)

    # Seasonal-pulse series: 3 rectangular pulses 52 blocks apart -> 6 recurrent CPs
    d_pulse = rng.integers(80, 120, size=n_axis, dtype=np.int64)
    for b_start, b_end in ((40, 65), (92, 117), (144, 169)):
        s_idx = first_screened + D030_BLOCK_LENGTH * b_start
        e_idx = first_screened + D030_BLOCK_LENGTH * (b_end + 1)
        d_pulse[s_idx:e_idx] += 300

    # Ordinary non-recurrent single-step series in the same tier
    d_ord = rng.integers(80, 120, size=n_axis, dtype=np.int64)
    d_ord[first_screened + 100 * D030_BLOCK_LENGTH :] += 2000

    # Confirm pulse library output independently on own block signal
    x_pulse = np.array(
        [
            math.log1p(
                sum(
                    int(d_pulse[first_screened + j * D030_BLOCK_LENGTH + k])
                    for k in range(D030_BLOCK_LENGTH)
                )
            )
            for j in range(D030_N_BLOCKS)
        ],
        dtype=np.float64,
    )
    pulse_scr = screen_series(x_pulse)
    assert pulse_scr is not None
    assert pulse_scr.change_points == (40, 66, 92, 118, 144, 170)
    assert all(ev.qualifying and ev.strong and ev.recurrent for ev in pulse_scr.events)

    # Independent counts from the ordinary series
    x_ord = np.array(
        [
            math.log1p(
                sum(
                    int(d_ord[first_screened + j * D030_BLOCK_LENGTH + k])
                    for k in range(D030_BLOCK_LENGTH)
                )
            )
            for j in range(D030_N_BLOCKS)
        ],
        dtype=np.float64,
    )
    ord_scr = screen_series(x_ord)
    assert ord_scr is not None
    expected_qual = sum(1 for ev in ord_scr.events if ev.qualifying and not ev.recurrent)
    expected_strong = sum(
        1 for ev in ord_scr.events if ev.qualifying and ev.strong and not ev.recurrent
    )
    assert expected_qual == 1
    assert expected_strong == 1

    fx = _write_fixture_from_specs(
        tmp_path,
        [
            ("Category_020", "Whse_A", "core", 0, d_pulse),
            ("Category_021", "Whse_A", "core", 0, d_ord),
        ],
    )
    outcome = run_screening(
        config_path=fx.config_path,
        output_path=tmp_path / "recurrent.md",
        git_info=lambda _: ("deadbeef", True),
        expected_series_sha256=fx.series_sha256,
        expected_meta_sha256=fx.meta_sha256,
        calibration_replicates=2,
        command_line="scripts/screen_natural_drift.py",
    )

    pulse_cp_rows = [
        cp for cp in outcome.change_points if cp.series_label == "Category_020 x Whse_A"
    ]
    assert len(pulse_cp_rows) == 6
    assert all(cp.qualifying and cp.recurrent for cp in pulse_cp_rows)
    assert all(seg.series_label != "Category_020 x Whse_A" for seg in outcome.segments)

    sec7_part = outcome.markdown.split("## 7. Natural Drift Segments")[1].split(
        "## 8. Screened Series With No Change Point"
    )[0]
    assert "Category_020 x Whse_A" not in sec7_part
    assert outcome.counts_by_tier["core"].n_qual == expected_qual
    assert outcome.counts_by_tier["core"].n_strong == expected_strong
    assert outcome.counts_by_tier["all"].n_qual == expected_qual
    assert outcome.counts_by_tier["all"].n_strong == expected_strong
