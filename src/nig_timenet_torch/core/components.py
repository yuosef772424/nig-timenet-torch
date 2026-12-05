"""Self-registering components: a function plus its frozen params dataclass plus its declarations, in ONE file.

PURPOSE:  ComponentRegistry (built on core.registry.Registry): `register(name, params=..., **decl)` as a decorator,
          strict `resolve({"name", "params"})`, a source-hash fingerprint, `describe()` for generated docs, and the
          catalog convention.
TAGS:     component, ComponentRegistry, register decorator, params dataclass, fingerprint, catalog, near duplicate
PITFALLS: source_hash is sha256 of the function's AND the params class's source, so a cosmetic edit changes the
          fingerprint (one recompute, by design); a second component with the same source_hash is refused ("make it
          a param"); registering runs at import time, so a component module must be imported once per process (the
          catalog imports it); resolve accepts exactly {"name"} or {"name", "params"}; decl values that are None
          count as missing (the scaffold writes None as a to-fill marker).

Convention: a component folder holds `catalog.py` with one `from . import <module>` line per component module;
commenting a line drops the component (a settings file naming it then fails with the known names). The folder's
modules each register at least one component (rule G9). `load_catalog(package)` imports `<package>.catalog`. Add a
component with `python -m tools.new_component`.
"""

import dataclasses
import hashlib
import importlib
import inspect
import json
import weakref
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from nig_timenet_torch.core.config import from_dict, to_dict
from nig_timenet_torch.core.registry import Contract, DuplicateNameError, Registry

__all__ = ["Component", "ComponentRegistry", "fingerprint", "load_catalog", "registries"]

_SPEC_KEYS = ("name", "params")


@dataclasses.dataclass(frozen=True)
class Component:
    kind: str
    name: str
    fn: Callable
    params: type
    decl: Mapping[str, Any]
    source_hash: str
    module: str


def _is_frozen_dataclass(obj: Any) -> bool:
    return isinstance(obj, type) and dataclasses.is_dataclass(obj) and obj.__dataclass_params__.frozen


def _source_text(obj: Any) -> str:
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return repr(obj)


class ComponentRegistry:
    """The registry of one component kind; ``required`` are the decl keys every component must give (not None)."""

    def __init__(self, kind: str, required: tuple[str, ...] = ()):
        self.kind = kind
        self.required = tuple(required)
        self._reg = Registry(kind, Contract(kind))
        _REGISTRIES.add(self)

    def register(self, name: str, *, params: type, **decl: Any) -> Callable[[Callable], Callable]:
        """Decorator: registers the function under ``name``; returns it unchanged."""
        def deco(fn: Callable) -> Callable:
            if not _is_frozen_dataclass(params):
                raise TypeError(f"{self.kind} {name!r}: params must be a frozen dataclass type, got {params!r}")
            missing = [k for k in self.required if decl.get(k) is None]
            if missing:
                raise ValueError(f"{self.kind} {name!r}: missing declaration(s) {missing} "
                                 f"(required: {list(self.required)}; None counts as missing)")
            if name in self._reg:
                raise DuplicateNameError(f"{self.kind} {name!r} is already registered: pick a new name")
            digest = hashlib.sha256((_source_text(fn) + _source_text(params)).encode()).hexdigest()
            for other in self._reg.values():
                if other.source_hash == digest:
                    raise ValueError(f"{self.kind} {name!r}: near-duplicate of {other.name}: make it a param")
            comp = Component(self.kind, name, fn, params, MappingProxyType(dict(decl)), digest,
                             getattr(fn, "__module__", ""))
            self._reg.register(name, comp, version=digest)
            return fn
        return deco

    def get(self, name: str) -> Component:
        return self._reg.get(name)

    def resolve(self, spec: Mapping) -> tuple[Component, Any]:
        """``{"name": n}`` or ``{"name": n, "params": {...}}`` -> (component, params instance); strict."""
        if not isinstance(spec, Mapping) or "name" not in spec or set(spec) - set(_SPEC_KEYS):
            raise ValueError(f"{self.kind} spec must be {{'name'}} or {{'name', 'params'}} keys only, got {spec!r}")
        comp = self._reg.get(spec["name"])   # an unknown name raises core.registry.UnknownNameError
        return comp, from_dict(comp.params, spec.get("params", {}), strict=True)

    def names(self) -> tuple[str, ...]:
        return self._reg.names()

    def __contains__(self, name: object) -> bool:
        return name in self._reg

    def __len__(self) -> int:
        return len(self._reg)

    def describe(self) -> list[dict]:
        """One dict per component (name, module, params fields with defaults, decl) for generated docs."""
        def shown(v: Any) -> Any:
            return _source_text(v).strip() if callable(v) else v

        out = []
        for c in self._reg.values():
            fields = [{"name": f.name,
                       "default": ("<required>" if f.default is dataclasses.MISSING
                                   and f.default_factory is dataclasses.MISSING
                                   else repr(f.default_factory()) if f.default is dataclasses.MISSING else f.default)}
                      for f in dataclasses.fields(c.params)]
            out.append({"name": c.name, "module": c.module, "params": fields,
                        "decl": {k: shown(v) for k, v in c.decl.items()}})
        return out


_REGISTRIES = weakref.WeakSet()


def registries() -> list["ComponentRegistry"]:
    """Every live ComponentRegistry of this process (what rule G9 and the generated docs read)."""
    return list(_REGISTRIES)


def fingerprint(component: Component, params: Any, inputs: Mapping[str, str] | None = None) -> str:
    """sha256 over kind, name, source hash, the params and the sorted inputs (name -> fingerprint)."""
    payload = {"kind": component.kind, "name": component.name, "source_hash": component.source_hash,
               "params": to_dict(params), "inputs": sorted((inputs or {}).items())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode()).hexdigest()


def load_catalog(package: str):
    """Import ``<package>.catalog`` (registering every component it lists) and return the module."""
    return importlib.import_module(f"{package}.catalog")
