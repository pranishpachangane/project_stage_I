"""Unit tests for pure markdown section and pipe-table parsing helpers."""

from __future__ import annotations

import pytest

from driftcl.dashboard.md_tables import (
    ReportFormatError,
    clean_cell,
    parse_ci,
    parse_float,
    parse_int,
    parse_mean_std,
    parse_pipe_table,
    split_sections,
)


def test_split_sections_handles_starting_at_section_two_and_crlf() -> None:
    lf_text = (
        "# Screening Report\n\n"
        "## 2. Provenance\n"
        "- Commit: `abc`\n\n"
        "## 3. Parameters\n"
        "- `k`: 5\n"
        "### Nested\n"
        "inside nested\n"
        "## 4. Accounting\n"
        "done\n"
    )
    crlf_text = lf_text.replace("\n", "\r\n")

    lf_sections = split_sections(lf_text, level=2, file_name="screen.md")
    crlf_sections = split_sections(crlf_text, level=2, file_name="screen.md")

    assert lf_sections == crlf_sections
    assert list(lf_sections.keys()) == ["2. Provenance", "3. Parameters", "4. Accounting"]
    assert "### Nested\ninside nested" in lf_sections["3. Parameters"]


def test_split_sections_closes_subsection_on_higher_heading_and_ignores_fences() -> None:
    text = "## A\n### Sub1\n```markdown\n### NotARealHeading\n```\nbody1\n## B\noutside sub1\n"
    subs = split_sections(text, level=3, file_name="doc.md")
    assert list(subs.keys()) == ["Sub1"]
    assert "outside sub1" not in subs["Sub1"]
    assert "### NotARealHeading" in subs["Sub1"]


def test_split_sections_raises_on_duplicate_heading_or_bad_level() -> None:
    with pytest.raises(ReportFormatError) as exc_info:
        split_sections("## Same\na\n## Same\nb\n", level=2, file_name="dup.md")
    assert exc_info.value.file_name == "dup.md"
    assert exc_info.value.section_heading == "Same"

    with pytest.raises(ValueError):
        split_sections("## A\n", level=0)


def test_parse_pipe_table_valid_and_crlf_identical() -> None:
    lf_body = (
        "Intro text.\n\n"
        "| Model | Seed | Run ID |\n"
        "|---|---|---|\n"
        "| static | 42 | `abc123` |\n"
        "| lightgbm | 43 | `def456` |\n\n"
        "Trailing note.\n"
    )
    crlf_body = lf_body.replace("\n", "\r\n")
    headers = ["Model", "Seed", "Run ID"]

    rows_lf = parse_pipe_table(lf_body, headers, file_name="r.md", section_heading="Run IDs")
    rows_crlf = parse_pipe_table(crlf_body, headers, file_name="r.md", section_heading="Run IDs")
    assert rows_lf == rows_crlf
    assert rows_lf == [
        ("static", "42", "`abc123`"),
        ("lightgbm", "43", "`def456`"),
    ]


def test_parse_pipe_table_error_cases() -> None:
    with pytest.raises(ReportFormatError) as missing_exc:
        parse_pipe_table("No table here.", ["A", "B"], file_name="f.md", section_heading="S")
    assert missing_exc.value.file_name == "f.md"
    assert missing_exc.value.section_heading == "S"

    renamed = "| Wrong | B |\n|---|---|\n| 1 | 2 |\n"
    with pytest.raises(ReportFormatError):
        parse_pipe_table(renamed, ["A", "B"], file_name="f.md", section_heading="S")

    wrong_cells = "| A | B |\n|---|---|\n| 1 | 2 | 3 |\n"
    with pytest.raises(ReportFormatError):
        parse_pipe_table(wrong_cells, ["A", "B"], file_name="f.md", section_heading="S")

    empty_rows = "| A | B |\n|---|---|\n\n"
    with pytest.raises(ReportFormatError):
        parse_pipe_table(empty_rows, ["A", "B"], file_name="f.md", section_heading="S")


def test_clean_cell_and_numeric_parsers() -> None:
    assert clean_cell("  **`abc`** ") == "abc"
    assert clean_cell(" 10,600* ") == "10,600*"

    assert parse_float("10,600*") == 10600.0
    assert parse_float("4.07x") == 4.07
    assert parse_float("N/A") is None
    assert parse_float("-0.0000") == 0.0
    assert parse_float("1.61e-16") == 1.61e-16

    assert parse_int("686,407,200*") == 686407200
    assert parse_int("+1") == 1
    assert parse_int("N/A") is None

    assert parse_mean_std("45252.06 ± 197.97") == (45252.06, 197.97)
    assert parse_mean_std("1.3785") == (1.3785, None)
    assert parse_ci("[-0.0351, -0.0239]") == (-0.0351, -0.0239)

    with pytest.raises(ValueError):
        parse_float("NaN")
    with pytest.raises(ValueError):
        parse_int("1.5")
    with pytest.raises(ValueError):
        parse_mean_std("N/A")
    with pytest.raises(ValueError):
        parse_ci("[0.5, -0.5]")
