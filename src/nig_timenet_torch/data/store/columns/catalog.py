"""Catalog of the store's column components: one `from . import <module>` line per component module.

PURPOSE:  Importing this module registers every listed column component; commenting a line drops that component.
TAGS:     catalog, column, component list, data store
PITFALLS: every sibling module must be listed here and register a component (rule G9, tests/test_components_rule.py).
"""
# ruff: noqa: F401, I001
from . import log_moves
from . import log_volume
from . import indicator
from . import close_return
from . import excursions
from . import dominant_excursion
from . import excursion_ratio
from . import returns
from . import range_rel
from . import candle_structure
from . import position_in_range
from . import vol_ratio
from . import volume_z
from . import time_features
from . import fractal
from . import rvi
from . import fisher
from . import vol_estimators
from . import mean_reversion
from . import jump
from . import supertrend
from . import rsi_divergence
from . import psar
from . import trend_age
from . import direction_consistency
from . import vol_asymmetry
from . import crash_rebound_regime
from . import risk_adj_momentum
from . import ath_distance
from . import vol_term_structure
from . import market_return
from . import market_lag_return
from . import market_correlation
from . import market_beta
from . import market_crash_rebound
from . import breadth
from . import momentum_rank
from . import orth_natr
