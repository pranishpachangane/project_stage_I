"""AST import boundary tests for src/driftcl/dashboard/."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = REPO_ROOT / "src" / "driftcl" / "dashboard"
FORBIDDEN_IMPORTS = frozenset({"torch", "lightgbm", "mlflow"})
ALLOWED_THIRD_PARTY = frozenset({"pandas", "yaml", "pydantic", "plotly", "streamlit"})


def _top_level_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            imported.add(node.module.split(".")[0])
    return imported


def test_dashboard_modules_do_not_import_heavy_ml_packages() -> None:
    py_files = sorted(DASHBOARD_DIR.glob("*.py"))
    assert py_files, "Expected at least one Python file under src/driftcl/dashboard/"

    allowed_roots = sys.stdlib_module_names | ALLOWED_THIRD_PARTY | {"driftcl"}
    for py_file in py_files:
        imports = _top_level_imports(py_file)
        forbidden_found = imports & FORBIDDEN_IMPORTS
        assert not forbidden_found, f"{py_file.name} imports forbidden packages: {forbidden_found}"
        unexpected = imports - allowed_roots
        assert not unexpected, f"{py_file.name} imports disallowed packages: {unexpected}"
