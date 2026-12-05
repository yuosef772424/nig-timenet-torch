"""Source components of the raw store: where one coin's base bars come from.

PURPOSE:  The SOURCES registry. A source is `fn(params, name) -> dict[str, np.ndarray]` with at least the columns
          ts (int64, bar open time in UTC ms), open, high, low, close, volume (float64); optional columns of
          RAW_COLUMNS may be present. Unsorted rows and duplicate times are allowed: the build sorts them and keeps the
          last of a duplicate. A coin that the source does not have raises FileNotFoundError.
TAGS:     source, SOURCES registry, raw bars, csv files, synthetic market, component
PITFALLS: register a new source in its own file and list it in catalog.py (rule G9); declarations: `description`.
"""

from nig_timenet_torch.core.components import ComponentRegistry
from nig_timenet_torch.core.schema import OHLCV_COLUMNS

__all__ = ["SOURCES", "REQUIRED_COLUMNS", "RAW_COLUMNS"]

SOURCES = ComponentRegistry("store_source", required=("description",))

REQUIRED_COLUMNS = ("ts", *OHLCV_COLUMNS)
RAW_COLUMNS = (*REQUIRED_COLUMNS, "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume")
