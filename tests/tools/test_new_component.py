"""tools/new_component.py: the scaffold writes an importable module that raises until its declarations are filled."""

import sys

import pytest

from tools import new_component as nc


@pytest.fixture
def folder(tmp_path, monkeypatch):
    pkg = tmp_path / "scaf_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "catalog.py").write_text("# components\n")
    (pkg / "regmod.py").write_text("from nig_timenet_torch.core.components import ComponentRegistry\n"
                                   "COLS = ComponentRegistry('col', required=('kind', 'warmup'))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield pkg
    for m in [m for m in sys.modules if m.startswith("scaf_pkg")]:
        del sys.modules[m]


def test_scaffold_writes_module_and_catalog_line(folder):
    target = nc.scaffold(folder, "my_osc", "scaf_pkg.regmod:COLS")
    text = target.read_text()
    assert "class MyOscParams" in text
    assert '@COLS.register("my_osc", params=MyOscParams, kind=None, warmup=None)' in text
    assert (folder / "catalog.py").read_text() == "# components\nfrom . import my_osc\n"
    import ast

    from tests.cards import card_problems, parse_card
    assert card_problems(parse_card(ast.get_docstring(ast.parse(text)))) == []


def test_scaffolded_module_raises_until_filled_then_registers(folder):
    nc.main(["--folder", str(folder), "--name", "my_osc", "--registry", "scaf_pkg.regmod:COLS"])
    import importlib
    with pytest.raises(ValueError, match="missing declaration"):
        importlib.import_module("scaf_pkg.my_osc")
    path = folder / "my_osc.py"
    path.write_text(path.read_text().replace("kind=None", "kind='osc'").replace("warmup=None", "warmup=3"))
    for m in [m for m in sys.modules if m.startswith("scaf_pkg.my_osc")]:
        del sys.modules[m]
    importlib.import_module("scaf_pkg.my_osc")
    from scaf_pkg.regmod import COLS
    assert COLS.names() == ("my_osc",)


def test_refusals(folder):
    nc.scaffold(folder, "a_b", "scaf_pkg.regmod:COLS")
    with pytest.raises(FileExistsError):
        nc.scaffold(folder, "a_b", "scaf_pkg.regmod:COLS")
    for bad in ("Camel", "1abc", "a-b", "a__b", ""):
        with pytest.raises(ValueError, match="snake_case"):
            nc.scaffold(folder, bad, "scaf_pkg.regmod:COLS")
    with pytest.raises(ValueError, match="no catalog.py"):
        nc.scaffold(folder.parent, "x", "scaf_pkg.regmod:COLS")
    with pytest.raises(ValueError, match="module>:<ATTR"):
        nc.scaffold(folder, "x", "scaf_pkg.regmod")
