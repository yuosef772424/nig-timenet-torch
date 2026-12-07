"""Round 12: the 96-bar build config. The 23-coin artifact's own data_settings (as `wide_cfg.py`), with the same
23 coins and the raw 1 h candles of round 10 (`/content/wide/raw_1h`, a superset), and only the 4 h window changed:
32 -> 96 bars (16 days). Round 10's check showed this source rebuilds the 23-coin features to within 1e-3.
Usage: w96_cfg.py OUT_JSON [WINDOW] [ARTIFACT_PATH] [ANCHOR_DAYS]"""
import json
import pickle
import sys
from pathlib import Path

D = Path("/content/drive/MyDrive/crypto_model")
meta = pickle.load(open(D / "torch_artifacts/preprocessing_output_1/meta.pkl", "rb"))
s = meta["data_settings"]
coins = [b["name"] for b in meta["asset_bounds"]]
s["source"].update({"root": "/content/wide", "raw_dir": "raw_1h", "coins": coins, "categories": [], "fetch": "vision",
                    "start": "2019-09-01", "fetch_workers": 16})
s["runtime"].update({"spill_dir": "/content/w96_spill"})
s["windows"]["window_sizes"] = {"4h": int(sys.argv[2]) if len(sys.argv) > 2 else 96}
if len(sys.argv) > 4:                     # round 14: close / volume scaled by the trailing ANCHOR_DAYS days
    s["scaling"] = {**s.get("scaling", {}), "anchor_days": int(sys.argv[4])}
s["output"].update({"path": sys.argv[3] if len(sys.argv) > 3 else "/content/w96_art", "overwrite": True,
                    "directory": "", "latest": False})
Path(sys.argv[1]).write_text(json.dumps(s, indent=1))
