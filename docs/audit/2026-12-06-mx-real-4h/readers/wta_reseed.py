"""2026-12-11, the TPU VM: the WTA / WTAN seeds whose worker refused to resume a T4 checkpoint (the code commit
changed). Their unfinished folds' checkpoint.pt is renamed (*.t4, kept), and each seed runs as its own job
(workers 1, rolling.seeds [s]) on the CPU. Usage: wta_reseed.py ARM:SEED [ARM:SEED ...]  (prints the commands)."""
import json
import sys
from pathlib import Path

D = Path("/content/drive/MyDrive/crypto/nig_timenet_runs")


def main(*pairs: str) -> None:
    for pair in pairs:
        arm, seed = pair.split(":")
        job = f"modular-rolling-y365{arm}-001"
        cfg = json.load(open(f"/content/cfg/{job}.json"))
        for ck in sorted((D / job / "train").glob(f"fold_*_seed_{seed}/**/checkpoint.pt")):
            fold = next(p.name for p in ck.parents if p.name.startswith("fold_"))
            if not (D / job / "out" / fold / "test_table.parquet").exists():
                ck.rename(ck.with_suffix(".pt.t4"))
                print(f"# set aside {ck}", flush=True)
        part = {**cfg, "workers": 1, "rolling": {**cfg["rolling"], "seeds": [int(seed)]}}
        path = Path(f"/content/cfg/{job}-s{seed}.json")
        path.write_text(json.dumps(part, indent=1))
        print(f"python -u -m nig_timenet_torch.jobs.rolling --config {path} --out {D / job / 'out'} --max-minutes 1200 "
              f"> {D / 'logs_roundwta' / f'{arm}_s{seed}_train.log'} 2>&1")


if __name__ == "__main__":
    main(*sys.argv[1:])
