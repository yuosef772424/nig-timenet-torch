"""Rule G9: legacy data modules leave `tests/components_allowlist.txt` when a PR changes them, and every module of a
component folder (a folder with catalog.py) is listed in its catalog and registers a component.

The allowlist only shrinks and a module a PR changes may not be on it. Base of the PR: as tests/test_cards.py
(env ``CARD_BASE``, else the merge-base with ``origin/main``; none: skip locally, FAIL when ``CARD_REQUIRE_BASE=1``).
"""

import ast
import gc
import importlib
import os
import sys

import pytest

from nig_timenet_torch.core.components import ComponentRegistry
from tests.cards import PKG_REL, ROOT, base_text, changed_modules, read_allowlist, resolve_base

ALLOWLIST_REL = "tests/components_allowlist.txt"
SRC = ROOT / "src"


def _allow() -> list[str]:
    return read_allowlist(ROOT / ALLOWLIST_REL)


def component_folder_problems(src_root, folders=None) -> list[str]:
    """Problems of every folder under ``src_root`` holding a catalog.py (``src_root`` must be importable: it is put on
    sys.path): a sibling module the catalog does not import, or one that registers no component."""
    problems = []
    src_root = type(SRC)(src_root)
    catalogs = sorted(src_root.rglob("catalog.py")) if folders is None else [f / "catalog.py" for f in folders]
    for cat in catalogs:
        folder = cat.parent
        pkg = ".".join(folder.relative_to(src_root).parts)
        listed = {a.name for n in ast.walk(ast.parse(cat.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)
                  and n.level == 1 and not n.module for a in n.names}
        mods = {p.stem for p in folder.glob("*.py")} - {"__init__", "catalog"}
        problems += [f"{pkg}.{m}: not imported by {pkg}.catalog" for m in sorted(mods - listed)]
        sys.path.insert(0, str(src_root))
        try:
            importlib.import_module(f"{pkg}.catalog")
        finally:
            sys.path.remove(str(src_root))
        registered = {c["module"] for r in gc.get_objects() if isinstance(r, ComponentRegistry) for c in r.describe()}
        problems += [f"{pkg}.{m}: registers no component" for m in sorted(mods & listed)
                     if f"{pkg}.{m}" not in registered]
    return problems


def _base_or_skip():
    base = resolve_base()
    if base is None:
        if os.environ.get("CARD_REQUIRE_BASE") == "1":
            pytest.fail("CARD_REQUIRE_BASE=1 but no base: set CARD_BASE or fetch origin/main (fetch-depth: 0)")
        pytest.skip("no base branch (CARD_BASE / origin/main): run in CI")
    return base


# --------------------------------------------------------------------------------------------- the repository
def test_listed_paths_exist_sorted_unique():
    allow = _allow()
    assert allow == sorted(set(allow)) and allow, "the list must be sorted, unique and non-empty"
    assert [p for p in allow if not (ROOT / p).is_file()] == [], "listed modules that do not exist (remove them)"
    assert all(p.startswith(f"{PKG_REL}/data/") for p in allow)


def test_allowlist_never_grows():
    base = _base_or_skip()
    old = base_text(ROOT, base, ALLOWLIST_REL)
    if old is None:
        pytest.skip("the base has no components allowlist yet (the PR that introduces it)")
    old = {ln.strip() for ln in old.splitlines() if ln.strip() and not ln.startswith("#")}
    assert set(_allow()) <= old, f"modules added to {ALLOWLIST_REL}: {sorted(set(_allow()) - old)}"


def test_changed_modules_are_not_on_the_list():
    base = _base_or_skip()
    old = base_text(ROOT, base, ALLOWLIST_REL)
    if old is None:
        pytest.skip("the base has no components allowlist yet (the PR that introduces it)")
    touched = {f"{PKG_REL}/{m}" for m in changed_modules(ROOT, base)}
    bad = sorted(touched & set(_allow()))
    assert not bad, f"rule G9: convert these into components (or delete them) and remove them from the list: {bad}"


def test_component_folders_are_complete():
    assert component_folder_problems(SRC) == []


# ------------------------------------------------------------------------------------ the check itself (temp folder)
def _folder(tmp_path, catalog, files):
    root = tmp_path / "src"
    pkg = root / "cfold"
    pkg.mkdir(parents=True)
    (root / "regs.py").write_text("from nig_timenet_torch.core.components import ComponentRegistry\n"
                                  "R = ComponentRegistry('thing')\n")
    (pkg / "__init__.py").write_text("")
    (pkg / "catalog.py").write_text(catalog)
    ok = ("from dataclasses import dataclass\nfrom regs import R\n\n@dataclass(frozen=True)\nclass P:\n"
          "    a: int = 1\n\n@R.register('{n}', params=P)\ndef {n}(x, p):\n    return {k}\n")
    for i, (name, registers) in enumerate(files.items()):
        (pkg / f"{name}.py").write_text(ok.format(n=name, k=i) if registers else "X = 1\n")
    return root


@pytest.fixture
def clean_modules():
    before = set(sys.modules)
    yield
    for m in set(sys.modules) - before:
        if m.split(".")[0] in ("cfold", "regs"):
            del sys.modules[m]


def test_a_complete_folder_passes(tmp_path, clean_modules):
    root = _folder(tmp_path, "from . import one, two\n", {"one": True, "two": True})
    assert component_folder_problems(root) == []


def test_unlisted_and_non_registering_modules_are_reported(tmp_path, clean_modules):
    root = _folder(tmp_path, "from . import one, plain\n", {"one": True, "plain": False, "orphan": True})
    assert component_folder_problems(root) == ["cfold.orphan: not imported by cfold.catalog",
                                               "cfold.plain: registers no component"]
