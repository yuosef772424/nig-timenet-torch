"""Write the wide-universe build config: the 23-coin artifact's own data_settings, with only the coin list (and where
the raw files go) changed. Coins: the 23 + the earliest-listed non-sealed coins (first 4 h candle in the HLCQ cache),
120 in all; the split keeps top_coins = 100 by train rows (the longest history), so 120 covers it."""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

from nig_timenet_torch.data_io.lock import is_sealed, load_lock

D = Path("/content/drive/MyDrive/crypto_model")
meta = pickle.load(open(D / "torch_artifacts/preprocessing_output_1/meta.pkl", "rb"))
s = meta["data_settings"]
base = [b["name"] for b in meta["asset_bounds"]]
lock = load_lock()
first = {}
for f in sorted((D / "candle_cache_4h_hlcqv").glob("*_4h_hlcqv.parquet")):
    name = f.name.split("_4h")[0]
    if is_sealed(name, lock):
        continue
    first[name] = pd.read_parquet(f, columns=["close"]).index.min()
order = sorted(first, key=lambda n: (first[n], n))
coins = list(base) + [n for n in order if n not in base]
coins = coins[:120]
latest = max(first.get(c, pd.Timestamp(0, tz="UTC")) for c in coins)
print("non-sealed in cache", len(first), "chosen", len(coins), "latest first candle", latest)
s["source"].update({"root": "/content/wide", "raw_dir": "raw_1h", "coins": coins, "categories": [], "fetch": "vision",
                    "start": "2019-09-01", "fetch_workers": 16})
s["runtime"].update({"spill_dir": "/content/wide_spill"})
# directory "" so the build writes only to path (the stored settings publish to the owner's preprocessed_data, latest)
s["output"].update({"path": "/content/wide_art", "overwrite": True, "directory": "", "latest": False})
Path(sys.argv[1]).write_text(json.dumps(s, indent=1))
