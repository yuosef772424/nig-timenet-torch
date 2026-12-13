"""Catalog of the store's normaliser components: one `from . import <module>` line per component module.

PURPOSE:  Importing this module registers every listed normaliser; commenting a line drops that component.
TAGS:     catalog, normalizer, component list, data store
PITFALLS: every sibling module must be listed here and register a component (rule G9, tests/test_components_rule.py).
"""
# ruff: noqa: F401, I001
from . import window_scale
from . import pct_change
from . import logret_std
from . import none
