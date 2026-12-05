"""core/components.py: registration errors, strict resolve, fingerprints, describe, load_catalog."""

import sys
from dataclasses import dataclass

import pytest

from nig_timenet_torch.core.components import ComponentRegistry, fingerprint, load_catalog
from nig_timenet_torch.core.registry import DuplicateNameError, UnknownNameError


@dataclass(frozen=True)
class P:
    length: int = 14
    mode: str = "a"


@dataclass(frozen=True)
class Q:
    other: float = 1.0


@dataclass
class Mutable:
    x: int = 0


def make():
    reg = ComponentRegistry("col", required=("kind", "warmup"))

    @reg.register("rsi", params=P, kind="osc", warmup=lambda p: p.length)
    def rsi(bars, p):
        return bars

    return reg


def test_register_and_describe():
    reg = make()
    assert reg.names() == ("rsi",) and "rsi" in reg and "x" not in reg and len(reg) == 1
    (d,) = reg.describe()
    assert d["name"] == "rsi" and d["module"] == __name__
    assert d["params"] == [{"name": "length", "default": 14}, {"name": "mode", "default": "a"}]
    assert d["decl"]["kind"] == "osc" and "lambda p: p.length" in d["decl"]["warmup"]


def test_register_errors():
    reg = make()
    with pytest.raises(TypeError, match="frozen dataclass"):
        reg.register("a", params=Mutable, kind="k", warmup=1)(lambda b, p: b)
    with pytest.raises(TypeError, match="frozen dataclass"):
        reg.register("a", params=int, kind="k", warmup=1)(lambda b, p: b)
    with pytest.raises(ValueError, match="missing declaration.*warmup"):
        reg.register("a", params=P, kind="k")(lambda b, p: b)
    with pytest.raises(ValueError, match="missing declaration.*kind"):
        reg.register("a", params=P, kind=None, warmup=1)(lambda b, p: b)
    with pytest.raises(DuplicateNameError):
        reg.register("rsi", params=P, kind="k", warmup=1)(lambda b, p: b)
    assert reg.names() == ("rsi",)


def test_near_duplicate_source_is_refused():
    reg = ComponentRegistry("col")

    def make_fn():
        def f(bars, p):
            return bars
        return f
    reg.register("one", params=P)(make_fn())
    with pytest.raises(ValueError, match="near-duplicate of one: make it a param"):
        reg.register("two", params=P)(make_fn())


def test_resolve_is_strict():
    reg = make()
    comp, p = reg.resolve({"name": "rsi"})
    assert comp.name == "rsi" and p == P()
    assert reg.resolve({"name": "rsi", "params": {"length": 21}})[1] == P(length=21)
    with pytest.raises(UnknownNameError, match="Did you mean 'rsi'"):
        reg.resolve({"name": "rss"})
    with pytest.raises(ValueError, match="unknown key"):
        reg.resolve({"name": "rsi", "params": {"lenght": 3}})
    for bad in ({}, {"params": {}}, {"name": "rsi", "extra": 1}, {"name": "rsi", "params": {}, "x": 1}, ["rsi"]):
        with pytest.raises(ValueError, match="spec must be"):
            reg.resolve(bad)


def test_fingerprint_changes_with_params_inputs_and_source():
    reg = make()
    comp, p = reg.resolve({"name": "rsi"})
    base = fingerprint(comp, p)
    assert base == fingerprint(comp, p, {}) and len(base) == 64
    assert fingerprint(comp, P(length=2)) != base
    assert fingerprint(comp, p, {"close": "abc"}) != base
    assert fingerprint(comp, p, {"close": "abc"}) != fingerprint(comp, p, {"close": "abd"})
    assert fingerprint(comp, p, {"a": "1", "b": "2"}) == fingerprint(comp, p, {"b": "2", "a": "1"})
    other = ComponentRegistry("col")

    @other.register("rsi", params=P)
    def rsi(bars, p):
        return bars + 1
    assert fingerprint(*other.resolve({"name": "rsi"})) != base      # source (and decl-free registry) differs
    reg2 = ComponentRegistry("col2")
    reg2.register("rsi", params=Q)(lambda b, p: b)
    assert fingerprint(*reg2.resolve({"name": "rsi"})) != base


def test_load_catalog_on_a_temp_package(tmp_path, monkeypatch):
    pkg = tmp_path / "cat_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "catalog.py").write_text("from . import one\n")
    (pkg / "one.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        mod = load_catalog("cat_pkg")
        assert mod.__name__ == "cat_pkg.catalog" and mod.one.X == 1
    finally:
        for m in [m for m in sys.modules if m.startswith("cat_pkg")]:
            del sys.modules[m]
