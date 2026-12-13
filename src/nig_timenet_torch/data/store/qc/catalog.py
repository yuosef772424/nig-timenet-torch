"""Catalog of the store's qc components: one `from . import <module>` line per component module.

PURPOSE:  Importing this module registers every listed qc component; commenting a line drops that component.
TAGS:     catalog, qc, component list, data store
PITFALLS: every sibling module must be listed here and register a component (rule G9, tests/test_components_rule.py).
"""
# ruff: noqa: F401, I001
from . import stale
from . import ohlc
from . import grid
