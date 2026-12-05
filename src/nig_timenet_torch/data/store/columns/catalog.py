"""Catalog of the store's column components: one `from . import <module>` line per component module.

PURPOSE:  Importing this module registers every listed column component; commenting a line drops that component.
TAGS:     catalog, columns, component list, data store
PITFALLS: every sibling module must be listed here and register a component (rule G9, tests/test_components_rule.py);
          the lead merges this list with the feature columns of builder C.
"""
# ruff: noqa: F401, I001
from . import close_return
from . import excursions
from . import dominant_excursion
from . import excursion_ratio
