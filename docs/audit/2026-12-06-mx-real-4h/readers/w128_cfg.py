"""Round W128's build configs (owner 2026-12-10: window 128 at stride 1, "logret_std" and Y365). The 23-coin
artifact's own data_settings and coins, read from the raw feature store (`data.feature_store`, source kind "store"),
with the 4 h window 32 -> 128 and one scaling:
  y365   : close / volume scaled by the coin's trailing 365 days (as y365_23_path5, `w96_cfg.py ... 365`);
  logret : price_norm_mode "logret" (close = log return vs the previous close; the modular stem standardises every
           channel with TRAIN statistics: the TF "logret_std").
Usage: w128_cfg.py OUT_JSON MODE STORE_DIR ARTIFACT_PATH [WINDOW]"""
import json
import pickle
import sys
from pathlib import Path

D = Path("/content/drive/MyDrive/crypto_model")
out, mode, store, art = sys.argv[1:5]
window = int(sys.argv[5]) if len(sys.argv) > 5 else 128
meta = pickle.load(open(D / "torch_artifacts/preprocessing_output_1/meta.pkl", "rb"))
s = meta["data_settings"]
coins = [b["name"] for b in meta["asset_bounds"]]
s["source"].update({"kind": "store", "root": store, "coins": coins, "categories": [], "fetch": "", "start": "",
                    "end": ""})
s["windows"]["window_sizes"] = {"4h": window}
scaling = {**s.get("scaling", {})}
if mode == "y365":
    scaling.update(anchor_days=365, price_norm_mode="window_scale")
elif mode == "logret":
    scaling.update(anchor_days=0, price_norm_mode="logret")
else:
    raise SystemExit(f"unknown mode {mode!r}: y365 or logret")
s["scaling"] = scaling
s["runtime"].update({"workers": 2, "spill_dir": "/content/w128_spill"})
s["output"].update({"path": art, "overwrite": True, "directory": "", "latest": False})
Path(out).write_text(json.dumps(s, indent=1))
print(f"{mode}: {len(coins)} coins, window {window}")
