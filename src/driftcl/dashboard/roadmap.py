"""Pure roadmap parser, status classifier, D-031 timeline extractor, and doc counters."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from driftcl.dashboard.md_tables import (
    ReportFormatError,
    clean_cell,
    normalize_newlines,
    parse_pipe_table,
    read_text,
    split_sections,
)

D031_NO_DRIFT_SENTENCE = "no drift-aware system exists"


@dataclass(frozen=True)
class MilestoneRow:
    """One milestone row from docs/BUILD_PLAN.md paired with derived status and evidence."""

    id: str
    name: str
    tier: str
    done_when: str
    status: str
    evidence: str


@dataclass(frozen=True)
class TimelineGroup:
    """One milestone group in the timeline strip (dates shown only if present in D-031)."""

    group: str
    milestones: str
    target_window: str
    status_summary: str


@dataclass(frozen=True)
class RoadmapSummary:
    """Derived milestone status table, progress counts, and D-031 timeline groups."""

    build_plan_path: Path
    project_state_path: Path
    decisions_path: Path
    rows: tuple[MilestoneRow, ...]
    done_count: int
    total_count: int
    timeline_groups: tuple[TimelineGroup, ...]


def _sub_row_ids(parent_id: str, all_ids: list[str]) -> list[str]:
    dash_prefix = f"{parent_id}-"
    letter_pattern = re.compile(rf"^{re.escape(parent_id)}[a-z]-")
    return [
        candidate
        for candidate in all_ids
        if candidate != parent_id
        and (candidate.startswith(dash_prefix) or letter_pattern.match(candidate) is not None)
    ]


def _extract_completed_lines(project_state_text: str) -> list[str]:
    sections = split_sections(project_state_text, level=2, file_name="PROJECT_STATE.md")
    if "Completed" not in sections:
        raise ReportFormatError("PROJECT_STATE.md", "Completed", "missing '## Completed' section")
    return [
        line.strip()
        for line in normalize_newlines(sections["Completed"]).split("\n")
        if line.strip()
    ]


def _match_rule2_lines(milestone_id: str, completed_lines: list[str]) -> list[str]:
    pattern = re.compile(
        rf"\bMilestone\s+{re.escape(milestone_id)}\s+(?:completed|Slice\s+\S+\s+completed)\b"
    )
    return [line for line in completed_lines if pattern.search(line) is not None]


def _match_ambiguous_bullet_lines(milestone_id: str, completed_lines: list[str]) -> list[str]:
    pattern = re.compile(rf"^-\s+(?:Milestone\s+)?{re.escape(milestone_id)}\b")
    return [line for line in completed_lines if pattern.match(line) is not None]


def _parse_d031_windows(decisions_text: str) -> dict[str, str]:
    sections = split_sections(decisions_text, level=2, file_name="DECISIONS.md")
    d031_heading = next((h for h in sections if h.startswith("D-031")), None)
    if d031_heading is None:
        raise ReportFormatError("DECISIONS.md", "D-031", "missing '## D-031' section")

    body = sections[d031_heading]
    windows: dict[str, str] = {}
    patterns = {
        "M5-1a_M5-1b": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M5-1a",
        "M5-2": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M5-2",
        "M6_M14": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M6",
        "M7": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M7",
        "M8": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M8",
        "M10": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*M10",
        "freeze": r"(\d{4}-\d{2}-\d{2})\s+is the experiment freeze",
        "report": r"(\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}):\s*report",
        "deadline": r"(\d{4}-\d{2}-\d{2}):\s*deadline",
        "cut_line": r"merged before\s+(\d{4}-\d{2}-\d{2})",
    }
    for key, pat in patterns.items():
        match = re.search(pat, body)
        if match is not None:
            windows[key] = match.group(1)
    return windows


def parse_roadmap(
    build_plan_text: str,
    project_state_text: str,
    decisions_text: str,
    *,
    build_plan_path: Path,
    project_state_path: Path,
    decisions_path: Path,
) -> RoadmapSummary:
    """Derive milestone statuses, counts, and D-031 timeline groups from repo docs."""
    raw_rows = parse_pipe_table(
        build_plan_text,
        ["#", "Milestone", "Tier", "Done when"],
        file_name=build_plan_path.name,
        section_heading="BUILD_PLAN",
    )
    parsed_items = [
        (clean_cell(r[0]), clean_cell(r[1]), clean_cell(r[2]), clean_cell(r[3])) for r in raw_rows
    ]
    all_ids = [item[0] for item in parsed_items]
    completed_lines = _extract_completed_lines(project_state_text)

    # First pass: leaf/direct status from Rule 1 and Rule 2.
    base_status: dict[str, tuple[str, str]] = {}
    for mid, _name, _tier, done_when in parsed_items:
        if "(done)" in done_when.lower():
            base_status[mid] = ("done", "Marked (done) in docs/BUILD_PLAN.md")
            continue
        rule2_matches = _match_rule2_lines(mid, completed_lines)
        if rule2_matches:
            base_status[mid] = (
                "done (evidence in PROJECT_STATE)",
                " | ".join(rule2_matches),
            )

    # Second pass: resolve parent milestones (Rule 3) and ambiguous rows ("see evidence").
    final_rows: list[MilestoneRow] = []
    for mid, name, tier, done_when in parsed_items:
        if mid in base_status:
            status, evidence = base_status[mid]
        else:
            sub_ids = _sub_row_ids(mid, all_ids)
            if sub_ids:
                done_subs = [sid for sid in sub_ids if sid in base_status]
                k = len(done_subs)
                n = len(sub_ids)
                if 0 < k < n:
                    status = "partial"
                    evidence = f"{k} of {n} sub-milestones done"
                elif k == n:
                    status = "see evidence"
                    evidence = (
                        f"{k} of {n} sub-milestones done ({', '.join(sub_ids)}); "
                        "parent row has no (done) marker in BUILD_PLAN.md"
                    )
                else:
                    status = "not started"
                    evidence = ""
            else:
                ambiguous_lines = _match_ambiguous_bullet_lines(mid, completed_lines)
                if ambiguous_lines:
                    status = "see evidence"
                    evidence = " | ".join(ambiguous_lines)
                else:
                    status = "not started"
                    evidence = ""

        final_rows.append(
            MilestoneRow(
                id=mid,
                name=name,
                tier=tier,
                done_when=done_when,
                status=status,
                evidence=evidence,
            )
        )

    done_count = sum(
        1 for row in final_rows if row.status in {"done", "done (evidence in PROJECT_STATE)"}
    )

    row_by_id = {row.id: row for row in final_rows}

    def _group_summary(ids: tuple[str, ...]) -> str:
        present = [row_by_id[mid] for mid in ids if mid in row_by_id]
        done_n = sum(1 for r in present if r.status in {"done", "done (evidence in PROJECT_STATE)"})
        return f"{done_n} of {len(present)} rows done"

    d031 = _parse_d031_windows(decisions_text)
    timeline_groups = (
        TimelineGroup(
            group="Foundation & Baselines",
            milestones="M0, M1, M2, M3, M4, H1, H2",
            target_window="no dates in D-031 (merged before 2026-12-05)",
            status_summary=_group_summary(("M0", "M1", "M2", "M3", "M4", "H1", "H2")),
        ),
        TimelineGroup(
            group="Pulled-Forward LightGBM & AN1",
            milestones="M8a-1, M8a-2, M8a-3, AN1-0, AN1-1, AN1-2",
            target_window="no dates in D-031 (merged before 2026-12-05)",
            status_summary=_group_summary(("M8a-1", "M8a-2", "M8a-3", "AN1-0", "AN1-1", "AN1-2")),
        ),
        TimelineGroup(
            group="M5-0 & M5-1 Screening",
            milestones="M5-0, M5-1a, M5-1b, M5-1c",
            target_window=f"D-031 target: {d031.get('M5-1a_M5-1b', 'unspecified')}",
            status_summary=_group_summary(("M5-0", "M5-1a", "M5-1b", "M5-1c")),
        ),
        TimelineGroup(
            group="M5-2 Drift Detector v1",
            milestones="M5-2",
            target_window=f"D-031 target: {d031.get('M5-2', 'unspecified')}",
            status_summary=_group_summary(("M5-2",)),
        ),
        TimelineGroup(
            group="M6 Walking Skeleton & M14 Start",
            milestones="M6, M14",
            target_window=f"D-031 target: {d031.get('M6_M14', 'unspecified')}",
            status_summary=_group_summary(("M6", "M14")),
        ),
        TimelineGroup(
            group="M7 Online EWC + Replay",
            milestones="M7",
            target_window=f"D-031 target: {d031.get('M7', 'unspecified')}",
            status_summary=_group_summary(("M7",)),
        ),
        TimelineGroup(
            group="M8 Per-Series Variant",
            milestones="M8",
            target_window=f"D-031 target: {d031.get('M8', 'unspecified')}",
            status_summary=_group_summary(("M8",)),
        ),
        TimelineGroup(
            group="M10 Benchmarking & Freeze",
            milestones="M10",
            target_window=(
                f"D-031 target: {d031.get('M10', 'unspecified')} "
                f"(freeze {d031.get('freeze', 'unspecified')})"
            ),
            status_summary=_group_summary(("M10",)),
        ),
        TimelineGroup(
            group="Report & Deadline",
            milestones="M14",
            target_window=(
                f"D-031 target: {d031.get('report', 'unspecified')}; "
                f"deadline {d031.get('deadline', 'unspecified')}"
            ),
            status_summary=_group_summary(("M14",)),
        ),
        TimelineGroup(
            group="Cut-Line T1 / T2 Scope",
            milestones="M9, M11, M12, M13",
            target_window=(
                "not scheduled in D-031 "
                f"(T1 only if M10 merged before {d031.get('cut_line', 'unspecified')})"
            ),
            status_summary=_group_summary(("M9", "M11", "M12", "M13")),
        ),
    )

    return RoadmapSummary(
        build_plan_path=build_plan_path,
        project_state_path=project_state_path,
        decisions_path=decisions_path,
        rows=tuple(final_rows),
        done_count=done_count,
        total_count=len(final_rows),
        timeline_groups=timeline_groups,
    )


def load_roadmap(
    build_plan_path: str | Path,
    project_state_path: str | Path,
    decisions_path: str | Path,
) -> RoadmapSummary:
    """Load docs/BUILD_PLAN.md, docs/PROJECT_STATE.md, and docs/DECISIONS.md into RoadmapSummary."""
    bp = Path(build_plan_path)
    ps = Path(project_state_path)
    dec = Path(decisions_path)
    return parse_roadmap(
        read_text(bp),
        read_text(ps),
        read_text(dec),
        build_plan_path=bp,
        project_state_path=ps,
        decisions_path=dec,
    )


def count_decisions(decisions_path: str | Path) -> int:
    """Count '## D-...' decision headings in docs/DECISIONS.md."""
    text = read_text(decisions_path)
    return len(re.findall(r"^## D-\d+\b", text, flags=re.MULTILINE))


def count_test_functions(tests_dir: str | Path) -> int:
    """Count test functions/methods named 'test_*' via AST across tests/*.py."""
    root = Path(tests_dir)
    count = 0
    for py_file in sorted(root.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test_"
            ):
                count += 1
    return count


def d031_confirms_no_drift_system(decisions_path: str | Path) -> bool:
    """Return True iff D-031 in docs/DECISIONS.md states that no drift-aware system exists."""
    sections = split_sections(read_text(decisions_path), level=2, file_name="DECISIONS.md")
    d031_heading = next((h for h in sections if h.startswith("D-031")), None)
    if d031_heading is None:
        return False
    return D031_NO_DRIFT_SENTENCE in sections[d031_heading].lower()
