#!/usr/bin/env bash
# Round DIRECT part 3: depth 0 / 1 / 2 / 4 of the direction towers x seeds 0 / 1 / 2 on the seven folds, on CPU cores.
# depth_grid.sh BASE_CONFIG.json ARTIFACT OUT_DIR [PARALLEL]     (run in the repository, environment loaded)
set -u
base=$1 art=$2 out=$3 par=${4:-6}
mkdir -p "$out/cfg"
python - "$base" "$art" "$out" <<'PY'
import copy, json, os, sys
base, art, out = sys.argv[1:]
c0 = json.load(open(base))
c0 = c0.get("config", c0)
folds, epochs, rows = (int(os.environ.get(k, d)) for k, d in (("FOLDS", 7), ("EPOCHS", 8), ("ROWS", 100000)))
for depth in (0, 1, 2, 4):
    for seed in (0, 1, 2):
        c = copy.deepcopy(c0)
        name = f"d{depth}_s{seed}"
        c.update(device="cpu", artifact=art, run_dir=f"/content/direct_runs/{os.path.basename(out)}/{name}", workers=1, max_rows=rows)
        c["rolling"].update(seeds=[seed], max_folds=folds)
        c["model_overrides"] = {"preset": ["relative", "direct"], "overrides": {
            "stem.d_model": 32, "towers.mean.width": 64, "towers.mean.depth": depth,
            "towers.mean.kind": "skip_mlp" if depth else "mlp"}}
        t = c["train"]
        t.update(compile="", epochs=epochs, decision_options=None, selection_metric="val_rank_ic_close_path",
                 target_options={"close": {"relative": "scaled", "risk_scaled": True, "path_bar": 5}})
        json.dump(c, open(f"{out}/cfg/{name}.json", "w"), indent=1)
PY
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= NIG_REPO_DIR=$PWD
ls "$out"/cfg/*.json | xargs -P "$par" -I{} bash -c 'n=$(basename {} .json); python -u -W ignore -m nig_timenet_torch.jobs.rolling --config {} --out "$0/$n" --max-minutes 240 > "$0/$n.log" 2>&1; echo "$n exit $?"' "$out"
