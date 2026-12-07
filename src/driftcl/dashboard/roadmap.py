"""Pure roadmap parser, status classifier, D-031 timeline extractor, and doc counters."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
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
class EvidenceItem:
    """One repository file path paired with an exact substring expected inside it."""

    file_path: str
    substring: str


@dataclass(frozen=True)
class StatusOverride:
    """Explicit roadmap override backed by verifiable repository evidence substrings."""

    id: str
    status: str
    label: str
    evidence_items: tuple[EvidenceItem, ...]


STATUS_OVERRIDES: dict[str, StatusOverride] = {
    "M4": StatusOverride(
        id="M4",
        status="done",
        label="done",
        evidence_items=(
            EvidenceItem(
                file_path="docs/DECISIONS.md",
                substring="D-004 Model architecture - frozen at M4 (confirmed 2026-11-16)",
            ),
            EvidenceItem(
                file_path="docs/PROJECT_STATE.md",
                substring="M4 closing slice",
            ),
            EvidenceItem(
                file_path="tests/test_batching.py",
                substring="def test_collate_with_padding",
            ),
        ),
    ),
    "M8": StatusOverride(
        id="M8",
        status="partial",
        label="LightGBM part done; per-series variant not started",
        evidence_items=(
            EvidenceItem(
                file_path="docs/BUILD_PLAN.md",
                substring="per-series (no backbone) variant",
            ),
            EvidenceItem(
                file_path="docs/PROJECT_STATE.md",
                substring="M8a Slice 3 (M8a-3) completed",
            ),
            EvidenceItem(
                file_path="docs/DECISIONS.md",
                substring="M8 per-series no-backbone variant",
            ),
        ),
    ),
}


@dataclass(frozen=True)
class MilestoneRow:
    """One milestone row from docs/BUILD_PLAN.md paired with derived status and source."""

    id: str
    name: str
    tier: str
    done_when: str
    status: str
    status_label: str
    source: str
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


def verify_override_evidence(
    repo_root: Path,
    overrides: Mapping[str, StatusOverride] = STATUS_OVERRIDES,
) -> None:
    """Verify every override evidence substring still exists in its named file."""
    for mid, override in overrides.items():
        for item in override.evidence_items:
            target = repo_root / item.file_path
            if not target.is_file():
                raise ReportFormatError(
                    item.file_path,
                    f"STATUS_OVERRIDES[{mid}]",
                    f"evidence file not found: {item.file_path}",
                )
            content = read_text(target)
            if item.substring not in content:
                raise ReportFormatError(
                    item.file_path,
                    f"STATUS_OVERRIDES[{mid}]",
                    f"expected substring {item.substring!r} not found",
                )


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


def _format_override_evidence(override: StatusOverride) -> str:
    refs = "; ".join(f'{item.file_path}: "{item.substring}"' for item in override.evidence_items)
    if override.label != override.status:
        return f"{override.label} ({refs})"
    return refs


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
    overrides: Mapping[str, StatusOverride] | None = None,
) -> RoadmapSummary:
    """Derive milestone statuses, sources, and D-031 timeline groups from repo docs."""
    active_overrides = STATUS_OVERRIDES if overrides is None else overrides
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

    # First pass: direct status from overrides, Rule 1 (done marker), and Rule 2 (PROJECT_STATE).
    base_done: dict[str, tuple[str, str, str]] = {}
    for mid, _name, _tier, done_when in parsed_items:
        if mid in active_overrides:
            ov = active_overrides[mid]
            if ov.status == "done":
                base_done[mid] = (ov.label, "override (D-035)", _format_override_evidence(ov))
            continue
        if "(done)" in done_when.lower():
            base_done[mid] = ("done", "BUILD_PLAN marker", "Marked (done) in docs/BUILD_PLAN.md")
            continue
        rule2_matches = _match_rule2_lines(mid, completed_lines)
        if rule2_matches:
            base_done[mid] = ("done", "PROJECT_STATE line", " | ".join(rule2_matches))

    # Second pass: finalize all rows, guarding parent rollups against false k-of-k completion.
    final_rows: list[MilestoneRow] = []
    for mid, name, tier, done_when in parsed_items:
        if mid in active_overrides:
            ov = active_overrides[mid]
            status = ov.status
            status_label = ov.label
            source = "override (D-035)"
            evidence = _format_override_evidence(ov)
        elif mid in base_done:
            status = "done"
            status_label, source, evidence = base_done[mid]
        else:
            sub_ids = _sub_row_ids(mid, all_ids)
            if sub_ids:
                done_subs = [sid for sid in sub_ids if sid in base_done]
                k = len(done_subs)
                n = len(sub_ids)
                if 0 < k < n:
                    status = "partial"
                    status_label = "partial"
                    source = "BUILD_PLAN marker"
                    evidence = f"{k} of {n} sub-milestones done"
                elif k == n:
                    # Parent row names work beyond sub-rows and has no (done) marker.
                    status = "see evidence"
                    status_label = "see evidence"
                    source = "BUILD_PLAN marker"
                    evidence = (
                        f"All {n} sub-milestones ({', '.join(sub_ids)}) done, "
                        "but parent row has no (done) marker"
                    )
                else:
                    status = "not started"
                    status_label = "not started"
                    source = "BUILD_PLAN marker"
                    evidence = ""
            else:
                ambiguous_lines = _match_ambiguous_bullet_lines(mid, completed_lines)
                if ambiguous_lines:
                    status = "see evidence"
                    status_label = "see evidence"
                    source = "PROJECT_STATE line"
                    evidence = " | ".join(ambiguous_lines)
                else:
                    status = "not started"
                    status_label = "not started"
                    source = "BUILD_PLAN marker"
                    evidence = ""

        final_rows.append(
            MilestoneRow(
                id=mid,
                name=name,
                tier=tier,
                done_when=done_when,
                status=status,
                status_label=status_label,
                source=source,
                evidence=evidence,
            )
        )

    done_count = sum(1 for row in final_rows if row.status == "done")
    row_by_id = {row.id: row for row in final_rows}

    def _group_summary(ids: tuple[str, ...]) -> str:
        present = [row_by_id[mid] for mid in ids if mid in row_by_id]
        done_n = sum(1 for r in present if r.status == "done")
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
    *,
    repo_root: Path | None = None,
) -> RoadmapSummary:
    """Load BUILD_PLAN, PROJECT_STATE, and DECISIONS, verifying D-035 override evidence."""
    bp = Path(build_plan_path)
    ps = Path(project_state_path)
    dec = Path(decisions_path)
    inferred_root = repo_root if repo_root is not None else bp.resolve().parents[1]
    verify_override_evidence(inferred_root, STATUS_OVERRIDES)
    return parse_roadmap(
        read_text(bp),
        read_text(ps),
        read_text(dec),
        build_plan_path=bp,
        project_state_path=ps,
        decisions_path=dec,
        overrides=STATUS_OVERRIDES,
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
