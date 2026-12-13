"""The feature store's build config (owner 2026-12-10: the raw 1h / 4h / 1d features, unscaled, by coin category).
The 23-coin artifact's own data_settings (as `w96_cfg.py`: the 18-feature production set), over every coin of the
extracted wide raw 1 h candles (`/content/wide/raw_1h`, about 120 coins). The window only gates too-short coins.
Usage: store_cfg.py OUT_JSON [RAW_ROOT]"""
import json
import pickle
import sys
from pathlib import Path

D = Path("/content/drive/MyDrive/crypto_model")
root = Path(sys.argv[2] if len(sys.argv) > 2 else "/content/wide")
meta = pickle.load(open(D / "torch_artifacts/preprocessing_output_1/meta.pkl", "rb"))
s = meta["data_settings"]
coins = sorted(p.name[:-4] for p in (root / "raw_1h").glob("*.csv"))
s["source"].update({"root": str(root), "raw_dir": "raw_1h", "pattern": "{name}.csv", "coins": coins,
                    "categories": [], "fetch": "", "start": "", "end": ""})
s["windows"].update({"tf_order": ["4h"], "window_sizes": {"4h": 32}})
s["runtime"].update({"workers": 2, "spill_dir": ""})
s["output"].update({"path": "", "directory": "", "latest": False})
Path(sys.argv[1]).write_text(json.dumps(s, indent=1))
print(f"{len(coins)} coins")
