"""Pure markdown section and pipe-table parsing helpers for committed reports."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*```")


class ReportFormatError(Exception):
    """Raised when a committed markdown report fails structural or value parsing."""

    def __init__(self, file_name: str, section_heading: str, reason: str) -> None:
        self.file_name = file_name
        self.section_heading = section_heading
        self.reason = reason
        super().__init__(f"{file_name} [{section_heading}]: {reason}")


def normalize_newlines(text: str) -> str:
    """Normalize CRLF and CR line endings to LF for line-ending-invariant parsing."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text(path: str | Path) -> str:
    """Read a UTF-8 text file and normalize line endings to LF."""
    return normalize_newlines(Path(path).read_text(encoding="utf-8"))


def split_sections(
    text: str,
    level: int,
    *,
    file_name: str = "<unknown>",
) -> dict[str, str]:
    """Split markdown text into an ordered mapping of heading -> body at ``level``."""
    if level < 1 or level > 6:
        raise ValueError(f"Heading level must be between 1 and 6, got {level}")

    normalized = normalize_newlines(text)
    sections: dict[str, str] = {}
    current_heading: str | None = None
    current_lines: list[str] = []
    in_fence = False

    for line in normalized.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if current_heading is not None:
                current_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match is not None:
                heading_level = len(match.group(1))
                heading_title = match.group(2).strip()
                if heading_level == level:
                    if current_heading is not None:
                        sections[current_heading] = "\n".join(current_lines).strip("\n")
                    if heading_title in sections:
                        raise ReportFormatError(
                            file_name,
                            heading_title,
                            f"duplicate level-{level} heading",
                        )
                    current_heading = heading_title
                    current_lines = []
                    continue
                if heading_level < level:
                    if current_heading is not None:
                        sections[current_heading] = "\n".join(current_lines).strip("\n")
                        current_heading = None
                        current_lines = []
                    continue

        if current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        sections[current_heading] = "\n".join(current_lines).strip("\n")

    return sections


def _split_pipe_row(
    line: str,
    *,
    file_name: str,
    section_heading: str,
) -> list[str]:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        raise ReportFormatError(
            file_name,
            section_heading,
            f"malformed pipe-table row: {stripped!r}",
        )
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_separator_row(cells: Sequence[str]) -> bool:
    if not cells:
        return False
    for cell in cells:
        token = cell.strip()
        if "-" not in token or any(ch not in "-:" for ch in token):
            return False
    return True


def parse_pipe_table(
    body: str,
    expected_headers: Sequence[str],
    *,
    file_name: str = "<unknown>",
    section_heading: str = "<unknown>",
) -> list[tuple[str, ...]]:
    """Parse the first markdown pipe table in ``body`` and validate its schema."""
    lines = normalize_newlines(body).split("\n")
    expected = list(expected_headers)

    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("|"):
            header_idx = idx
            break

    if header_idx is None:
        raise ReportFormatError(file_name, section_heading, "missing pipe table")

    if header_idx + 1 >= len(lines) or not lines[header_idx + 1].strip().startswith("|"):
        raise ReportFormatError(file_name, section_heading, "missing pipe-table separator row")

    headers = _split_pipe_row(
        lines[header_idx],
        file_name=file_name,
        section_heading=section_heading,
    )
    if headers != expected:
        raise ReportFormatError(
            file_name,
            section_heading,
            f"expected headers {expected!r}, got {headers!r}",
        )

    separator_cells = _split_pipe_row(
        lines[header_idx + 1],
        file_name=file_name,
        section_heading=section_heading,
    )
    if len(separator_cells) != len(expected) or not _is_separator_row(separator_cells):
        raise ReportFormatError(
            file_name,
            section_heading,
            f"invalid separator row for {len(expected)} columns",
        )

    rows: list[tuple[str, ...]] = []
    for line in lines[header_idx + 2 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        cells = _split_pipe_row(
            stripped,
            file_name=file_name,
            section_heading=section_heading,
        )
        if len(cells) != len(expected):
            raise ReportFormatError(
                file_name,
                section_heading,
                f"expected {len(expected)} cells, got {len(cells)} in row {stripped!r}",
            )
        rows.append(tuple(cells))

    if not rows:
        raise ReportFormatError(file_name, section_heading, "pipe table has no data rows")

    return rows


def clean_cell(value: str) -> str:
    """Strip surrounding whitespace, backticks, and markdown bold markers."""
    text = value.strip()
    while True:
        changed = False
        if len(text) >= 2 and text.startswith("`") and text.endswith("`"):
            text = text[1:-1].strip()
            changed = True
        if len(text) >= 4 and text.startswith("**") and text.endswith("**"):
            text = text[2:-2].strip()
            changed = True
        if not changed:
            break
    return text


def parse_float(value: str) -> float | None:
    """Parse a float cell (commas, trailing '*' or 'x', 'N/A' -> None)."""
    text = clean_cell(value)
    if text == "N/A":
        return None
    cleaned = text.replace(",", "")
    if cleaned.endswith(("*", "x")):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError(f"Cannot parse float from {value!r}")
    parsed = float(cleaned)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float in {value!r}")
    return parsed


def parse_int(value: str) -> int | None:
    """Parse an integer cell (commas, trailing '*', 'N/A' -> None)."""
    text = clean_cell(value)
    if text == "N/A":
        return None
    cleaned = text.replace(",", "")
    if cleaned.endswith("*"):
        cleaned = cleaned[:-1].strip()
    if not cleaned or not re.fullmatch(r"[+-]?\d+", cleaned):
        raise ValueError(f"Cannot parse int from {value!r}")
    return int(cleaned)


def parse_mean_std(value: str) -> tuple[float, float | None]:
    """Parse 'mean ± std' or a single mean value into ``(mean, std | None)``."""
    text = clean_cell(value)
    if "±" in text:
        parts = [part.strip() for part in text.split("±")]
        if len(parts) != 2:
            raise ValueError(f"Malformed mean ± std value: {value!r}")
        mean_val = parse_float(parts[0])
        std_val = parse_float(parts[1])
        if mean_val is None or std_val is None:
            raise ValueError(f"Unexpected N/A in mean ± std value: {value!r}")
        return mean_val, std_val

    mean_val = parse_float(text)
    if mean_val is None:
        raise ValueError(f"Unexpected N/A in mean value: {value!r}")
    return mean_val, None


def parse_ci(value: str) -> tuple[float, float]:
    """Parse '[lo, hi]' into ``(lo, hi)``."""
    text = clean_cell(value)
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"Malformed interval (expected brackets): {value!r}")
    inner = text[1:-1].strip()
    parts = [part.strip() for part in inner.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Malformed interval (expected 2 bounds): {value!r}")
    lo = parse_float(parts[0])
    hi = parse_float(parts[1])
    if lo is None or hi is None:
        raise ValueError(f"Unexpected N/A in interval: {value!r}")
    if lo > hi:
        raise ValueError(f"Interval lower bound exceeds upper bound: {value!r}")
    return lo, hi
