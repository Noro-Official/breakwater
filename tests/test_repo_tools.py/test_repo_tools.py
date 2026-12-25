"""Run the self-contained Python snippets from the docs.

Every Python fenced block in README.md, docs/QUICKSTART.md and
(when present) docs/for/ is syntax-checked. Blocks that are
self-contained are also executed in a temporary directory.
Blocks that need names or data supplied by the reader, or that
import optional dependencies, are skipped with a reason.
"""

from __future__ import annotations

import ast
import builtins
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC_SOURCES = [ROOT / "README.md", ROOT / "docs" / "QUICKSTART.md"]
# Core dependencies (see pyproject.toml) plus this package itself.
ALLOWED_IMPORTS = {"breakwater", "breakwater_qec", "numpy", "scipy"}
FENCE = re.compile(
    r"^```[ \t]*(?:python|py)\b[^\n]*\n(.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class Snippet:
    source: str
    index: int
    code: str

    @property
    def id(self) -> str:
        return f"{self.source}:{self.index}"


def _collect_snippets() -> list[Snippet]:
    sources = [path for path in DOC_SOURCES if path.exists()]
    for_dir = ROOT / "docs" / "for"
    if for_dir.is_dir():
        sources.extend(sorted(for_dir.rglob("*.md")))
    snippets: list[Snippet] = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(ROOT).as_posix()
        for index, match in enumerate(FENCE.finditer(text), start=1):
            snippets.append(Snippet(relative, index, match.group(1)))
    return snippets


SNIPPETS = _collect_snippets()


def _defined_names(tree: ast.AST) -> set[str]:
    defined: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    defined.add(alias.asname or alias.name)
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            defined.update(node.names)
    return defined


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])
    return modules


def _skip_reason(code: str) -> str | None:
    """Return why a snippet cannot run standalone, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax error (covered by the syntax test)"
    optional = sorted(
        module
        for module in _imported_modules(tree)
        if module not in sys.stdlib_module_names
        and module not in ALLOWED_IMPORTS
    )
    if optional:
        return f"optional dependency: {', '.join(optional)}"
    loaded = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    undefined = sorted(
        loaded - _defined_names(tree) - set(dir(builtins))
    )
    if undefined:
        return f"reader-supplied names: {', '.join(undefined)}"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "input":
            return "reader-supplied input"
        if isinstance(node.func, ast.Name) and node.func.id == "open":
            if node.args and isinstance(node.args[0], ast.Constant):
                mode = "r"
                if len(node.args) > 1 and isinstance(
                    node.args[1], ast.Constant
                ):
                    mode = str(node.args[1].value)
                path = Path(str(node.args[0].value))
                if "w" not in mode and not (ROOT / path).exists():
                    return f"reader-supplied data file: {path}"
    return None


def test_docs_python_snippets_are_collected() -> None:
    assert SNIPPETS, "no Python snippets found in the docs"


@pytest.mark.parametrize("snippet", SNIPPETS, ids=lambda s: s.id)
def test_docs_python_snippet_syntax(snippet: Snippet) -> None:
    compile(snippet.code, snippet.id, "exec")


@pytest.mark.parametrize("snippet", SNIPPETS, ids=lambda s: s.id)
def test_docs_python_snippet_runs(snippet: Snippet, tmp_path: Path) -> None:
    reason = _skip_reason(snippet.code)
    if reason is not None:
        pytest.skip(reason)
    script = tmp_path / "snippet.py"
    script.write_text(snippet.code, encoding="utf-8")
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (
        f"{snippet.id} failed:\n{result.stdout}\n{result.stderr}"
    )


def test_classifier_skips_reader_supplied_names() -> None:
    reason = _skip_reason("print(result)\n")
    assert reason is not None and "reader-supplied" in reason


def test_classifier_skips_optional_dependencies() -> None:
    reason = _skip_reason("import stim\n")
    assert reason is not None and "optional dependency" in reason
