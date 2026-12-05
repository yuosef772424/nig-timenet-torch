"""Catalog of the store's sources components: one `from . import <module>` line per component module.

PURPOSE:  Importing this module registers every listed sources component; commenting a line drops that component.
TAGS:     catalog, sources, component list, data store
PITFALLS: every sibling module must be listed here and register a component (rule G9, tests/test_components_rule.py).
"""
# ruff: noqa: F401, I001
from . import csv_files
from . import synthetic
