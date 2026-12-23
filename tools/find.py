"""Find the module for a job, who uses a module, and which tests a change touches, without reading the whole map.

PURPOSE:  ``python -m tools.find <words>`` prints the best modules of src/, lab/ and tools/ (path and one line);
  ``--users <path>`` prints what imports a module; ``--tests [paths]`` prints the pytest line for the changed modules.
TAGS:     tools, find, search, navigate, map, cards, users, importers, affected tests
PITFALLS: ``--tests`` follows DIRECT imports only, so it is the quick check while working: the full suite still runs
  before a PR. A module loaded by name (a registry, a job entry) shows no user here.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from tests.cards import module_docstring, parse_card, title_of
from tools._git import git

ROOT = Path(__file__).resolve().parent.parent
CODE = ("src", "lab", "tools")
#: weight of a word found in the path, the tags, the purpose and the rest of the docstring
WEIGHTS = (6, 4, 3, 1)


def _files(root: Path, tops: Iterable[str]) -> list[Path]:
    return [p for top in tops for p in sorted((root / top).rglob("*.py")) if "__pycache__" not in p.parts]


def module_name(root: Path, path: Path) -> str:
    """Dotted import name of a file (``src/`` is an import root; a package is named by its folder)."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    parts = parts[1:] if parts[0] == "src" else parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def search(root: Path, words: list[str], top: int = 8) -> list[tuple[str, str]]:
    """(path, purpose) of the ``top`` best matches; a match holds at least half of the words, all of them first."""
    stems = [w.lower().rstrip("s") for w in words]
    hits = []
    for path in _files(root, CODE):
        doc = module_docstring(path.read_text(encoding="utf-8")) or ""
        card, rel = parse_card(doc), path.relative_to(root).as_posix()
        purpose = card.get("PURPOSE") or title_of(doc)
        fields = [f.lower() for f in (rel, card.get("TAGS", ""), purpose, doc)]
        scores = [max((w for w, f in zip(WEIGHTS, fields, strict=True) if s in f), default=0) for s in stems]
        found = sum(1 for s in scores if s)
        if 2 * found >= len(stems) and found:
            hits.append((-found, -sum(scores), rel, " ".join(purpose.split())))
    return [(rel, purpose) for _, _, rel, purpose in sorted(hits)[:top]]


def imports_of(path: Path) -> set[str]:
    """Every dotted name a file imports; ``from a import b`` gives both ``a`` and ``a.b`` (b may be a module)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
    return names


def users(root: Path, paths: Iterable[str], tops: Iterable[str]) -> list[str]:
    """The files under ``tops`` that import one of the modules ``paths``."""
    wanted = {module_name(root, root / p) for p in paths}
    return [f.relative_to(root).as_posix() for f in _files(root, tops) if wanted & imports_of(f)]


def changed(root: Path, base: str) -> list[str]:
    """Python files that differ from the merge-base with ``base``, the uncommitted ones included."""
    fork = (git(root, "merge-base", base, "HEAD") or "HEAD").strip()
    out = (git(root, "diff", "--name-only", fork) or "") + "\n"
    out += git(root, "ls-files", "--others", "--exclude-standard") or ""
    return sorted({p for p in out.split("\n") if p.endswith(".py") and (root / p).is_file()})


def tests_for(root: Path, paths: list[str]) -> list[str]:
    """The test files to run for ``paths``: those that import a changed module, and the changed tests themselves."""
    own = {p for p in paths if re.search(r"(^|/)test_[^/]*\.py$", p)}
    code = [p for p in paths if p not in own]
    return sorted(own | {t for t in users(root, code, ("tests",)) if Path(t).name.startswith("test_")})


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.find", description=__doc__.split("\n\n")[0])
    p.add_argument("words", nargs="*", help="words to look for, or the files of --users / --tests")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--users", action="store_true", help="print the files that import the given modules")
    mode.add_argument("--tests", action="store_true", help="print the pytest line (default: what differs from --base)")
    p.add_argument("--base", default="origin/main")
    p.add_argument("--top", type=int, default=8)
    a = p.parse_args(argv)
    if not a.tests and not a.words:
        p.error("give the words to look for, or a file with --users")
    for w in a.words if a.users or a.tests else ():
        if not (root / w).is_file():
            p.error(f"no such file: {w}")
    if a.tests:
        found = tests_for(root, a.words or changed(root, a.base))
        print("pytest -q " + " ".join(found) if found else "no test imports these files directly: run pytest -q")
    elif a.users:
        print("\n".join(users(root, a.words, (*CODE, "tests"))) or "no direct importer")
    else:
        hits = search(root, a.words, a.top)
        print("\n".join(f"{rel}\n    {purpose}" for rel, purpose in hits) or "nothing found: try other words")
        return 0 if hits else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
