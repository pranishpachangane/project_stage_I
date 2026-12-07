"""Tests for Roadmap parsing and status classification rules."""

from __future__ import annotations

from pathlib import Path

from driftcl.dashboard.roadmap import load_roadmap, parse_roadmap

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_roadmap_status_rules() -> None:
    build_plan = (
        "# BUILD_PLAN\n\n"
        "| # | Milestone | Tier | Done when |\n"
        "|---|---|---|---|\n"
        "| M0 | Init | T0 | Initialized |\n"
        "| M2 | Stream | T0 | Emits ticks |\n"
        "| M4 | Freeze | T0 | Frozen |\n"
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
        "- M4 closing slice: frozen\n"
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
    )
    by_id = {row.id: row for row in summary.rows}

    assert by_id["M5-0"].status == "done"
    assert by_id["M0"].status == "done (evidence in PROJECT_STATE)"
    assert by_id["M2"].status == "done (evidence in PROJECT_STATE)"
    assert by_id["M4"].status == "see evidence"
    assert "M4 closing slice" in by_id["M4"].evidence
    assert by_id["M5"].status == "partial"
    assert by_id["M5"].evidence == "1 of 2 sub-milestones done"
    assert by_id["M5-1"].status == "not started"
    assert by_id["M6"].status == "not started"
    assert summary.done_count == 3
    assert summary.total_count == 7


def test_real_docs_roadmap_statuses() -> None:
    summary = load_roadmap(
        REPO_ROOT / "docs" / "BUILD_PLAN.md",
        REPO_ROOT / "docs" / "PROJECT_STATE.md",
        REPO_ROOT / "docs" / "DECISIONS.md",
    )
    by_id = {row.id: row for row in summary.rows}

    assert by_id["M5-1c"].status == "done"
    assert by_id["M5-2"].status == "not started"
    assert by_id["M12"].status == "not started"
    assert by_id["M6"].status == "not started"
    assert by_id["M5"].status == "partial"
    assert by_id["M5"].evidence == "4 of 5 sub-milestones done"
    assert by_id["M4"].status == "see evidence"
    assert by_id["M8"].status == "see evidence"
    assert summary.done_count == 16
    assert summary.total_count == 28
