"""Tests for Roadmap parsing, D-035 overrides, and status classification rules."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from driftcl.dashboard.md_tables import ReportFormatError, read_text
from driftcl.dashboard.roadmap import (
    STATUS_OVERRIDES,
    EvidenceItem,
    StatusOverride,
    load_roadmap,
    parse_roadmap,
    verify_override_evidence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_roadmap_status_rules() -> None:
    build_plan = (
        "# BUILD_PLAN\n\n"
        "| # | Milestone | Tier | Done when |\n"
        "|---|---|---|---|\n"
        "| M0 | Init | T0 | Initialized |\n"
        "| M2 | Stream | T0 | Emits ticks |\n"
        "| M5 | Drift | T0 | Parent |\n"
        "| M5-0 | Prereq | T0 | Prereq (done) |\n"
        "| M5-1 | Detector | T0 | Not yet |\n"
        "| M6 | Skeleton | T0 | End-to-end |\n"
    )
    project_state = (
        "# PROJECT_STATE\n\n"
        "## Completed\n"
        "- Milestone M0 completed\n"
        "- Milestone M2 Slice 1 completed\n"
    )
    decisions = (
        "# DECISIONS\n\n"
        "## D-031 Schedule\n"
        "2026-12-07 to 2026-12-13: M5-1a\n"
        "2026-12-14 to 2026-12-27: M5-2\n"
        "2026-12-28 to 2027-01-10: M6\n"
        "2027-01-11 to 2027-01-24: M7\n"
        "2027-01-25 to 2027-01-31: M8\n"
        "2027-02-01 to 2027-02-14: M10\n"
        "2027-02-14 is the experiment freeze\n"
        "2027-02-15 to 2027-02-28: report\n"
        "2027-03-01: deadline\n"
        "merged before 2027-02-07\n"
    )

    summary = parse_roadmap(
        build_plan,
        project_state,
        decisions,
        build_plan_path=Path("BUILD_PLAN.md"),
        project_state_path=Path("PROJECT_STATE.md"),
        decisions_path=Path("DECISIONS.md"),
        overrides={},
    )
    by_id = {row.id: row for row in summary.rows}

    assert by_id["M5-0"].status == "done"
    assert by_id["M5-0"].source == "BUILD_PLAN marker"
    assert by_id["M0"].status == "done"
    assert by_id["M0"].source == "PROJECT_STATE line"
    assert by_id["M2"].status == "done"
    assert by_id["M2"].source == "PROJECT_STATE line"
    assert by_id["M5"].status == "partial"
    assert by_id["M5"].evidence == "1 of 2 sub-milestones done"
    assert by_id["M5-1"].status == "not started"
    assert by_id["M6"].status == "not started"
    assert summary.done_count == 3
    assert summary.total_count == 6


def test_real_docs_roadmap_statuses_and_override_evidence() -> None:
    verify_override_evidence(REPO_ROOT, STATUS_OVERRIDES)

    summary = load_roadmap(
        REPO_ROOT / "docs" / "BUILD_PLAN.md",
        REPO_ROOT / "docs" / "PROJECT_STATE.md",
        REPO_ROOT / "docs" / "DECISIONS.md",
        repo_root=REPO_ROOT,
    )
    by_id = {row.id: row for row in summary.rows}

    # No row may remain "see evidence" after A1 overrides.
    assert all(row.status != "see evidence" for row in summary.rows)
    assert all(row.status in {"done", "partial", "not started"} for row in summary.rows)

    # M4 & M8 overrides
    assert by_id["M4"].status == "done"
    assert by_id["M4"].status_label == "done"
    assert by_id["M4"].source == "override (D-035)"

    assert by_id["M8"].status == "partial"
    assert by_id["M8"].status_label == "LightGBM part done; per-series variant not started"
    assert by_id["M8"].source == "override (D-035)"

    # M2 & M3 keep done status with PROJECT_STATE line source
    assert by_id["M2"].status == "done"
    assert by_id["M2"].source == "PROJECT_STATE line"
    assert "Slice 1 completed" in by_id["M2"].evidence
    assert by_id["M3"].status == "done"
    assert by_id["M3"].source == "PROJECT_STATE line"

    # Existing checks
    assert by_id["M5-1c"].status == "done"
    assert by_id["M5-1c"].source == "BUILD_PLAN marker"
    assert by_id["M5-2"].status == "not started"
    assert by_id["M12"].status == "not started"
    assert by_id["M6"].status == "not started"
    assert by_id["M5"].status == "partial"
    assert by_id["M5"].evidence == "4 of 5 sub-milestones done"


def test_m8_parent_rollup_never_produces_three_of_three_done() -> None:
    # Even with overrides removed, a parent row whose sub-rows are 3/3 done without (done)
    # must never be reported as "done" or "3 of 3 done".
    summary_no_ov = parse_roadmap(
        read_text(REPO_ROOT / "docs" / "BUILD_PLAN.md"),
        read_text(REPO_ROOT / "docs" / "PROJECT_STATE.md"),
        read_text(REPO_ROOT / "docs" / "DECISIONS.md"),
        build_plan_path=REPO_ROOT / "docs" / "BUILD_PLAN.md",
        project_state_path=REPO_ROOT / "docs" / "PROJECT_STATE.md",
        decisions_path=REPO_ROOT / "docs" / "DECISIONS.md",
        overrides={},
    )
    m8_no_ov = {row.id: row for row in summary_no_ov.rows}["M8"]
    assert m8_no_ov.status != "done"
    assert "3 of 3" not in m8_no_ov.evidence


def test_stale_override_evidence_raises_report_format_error() -> None:
    stale = {
        "M4": StatusOverride(
            id="M4",
            status="done",
            label="done",
            evidence_items=(EvidenceItem("docs/DECISIONS.md", "NON_EXISTENT_SUBSTRING_XYZ"),),
        )
    }
    with pytest.raises(ReportFormatError):
        verify_override_evidence(REPO_ROOT, stale)


def test_no_per_series_no_backbone_forecaster_exists_under_src() -> None:
    src_root = REPO_ROOT / "src"
    for py_file in sorted(src_root.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        # Exclude our own roadmap override strings inside dashboard/roadmap.py
        if py_file != REPO_ROOT / "src" / "driftcl" / "dashboard" / "roadmap.py":
            assert "no-backbone" not in source.lower(), f"Found 'no-backbone' in {py_file}"
            assert "no_backbone" not in source.lower(), f"Found 'no_backbone' in {py_file}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert "perseries" not in node.name.lower(), (
                    f"Found PerSeries class {node.name} in {py_file}"
                )
