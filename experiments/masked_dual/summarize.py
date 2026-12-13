"""Print mean +- std over seeds of results.json."""
import json, sys
from pathlib import Path
import numpy as np

p = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results.json")
R = json.loads(p.read_text())
print("meta", R["meta"])


def ms(vals, f="{:+.4f}"):
    v = np.array(vals, float)
    return (f + " ± " + f.replace("+", "")).format(np.nanmean(v), np.nanstd(v))


for name, runs in R["runs"].items():
    print(f"\n######## variant: {name}  ({len(runs)} seeds)")
    for split in ["val", "test"]:
        print(f"-- forecast {split}")
        for k in ["nll", "nll_base", "nll_rv", "dnll", "dnll_vs_rv", "ic", "dir_acc", "r2", "z_std", "cov68", "cov95"]:
            print(f"   {k:11s} {ms([r[split][k] for r in runs])}")
    if "ridge" in runs[0]:
        print(f"-- ridge baseline (last 8 returns + realised vol): val IC {ms([r['ridge']['val']['ic'] for r in runs])}  test IC {ms([r['ridge']['test']['ic'] for r in runs])}  test dir_acc {ms([r['ridge']['test']['dir_acc'] for r in runs])}")
    print("-- reconstruction (masked MSE, normalised units; mean-baseline = 1.0)")
    for k in ["train_masked_mse", "val_masked_mse", "test_masked_mse"]:
        print(f"   {k:17s} {ms([r['rec'][k] for r in runs], '{:.3f}')}")
    print("-- test: forecast skill by quartile of the diagnostics (mean over seeds)")
    for key in ["rec_err", "unc"]:
        print(f"   by {key}: quartile  n   IC(mu,y)  mean|y| bps   NLL")
        for q in range(4):
            b = [r["buckets"][key][q] for r in runs]
            print(f"        Q{q+1}     {int(np.mean([x['n'] for x in b])):5d}  {np.mean([x['ic'] for x in b]):+.4f}   {np.mean([x['abs_y_bps'] for x in b]):7.1f}   {np.mean([x['nll'] for x in b]):+.4f}")
    print(f"   corr(rec_err, unc) val {ms([r['corr_rec_unc'] for r in runs])} | corr(rec_err,|y|) test {ms([r['corr_rec_absy'] for r in runs])} | corr(unc,|y|) test {ms([r['corr_unc_absy'] for r in runs])}")
    print("-- trading (1-candle hold, fee 0.0008/side; bps per trade, t-stat of net mean)")
    for rule in runs[0]["rules"]:
        for split in ["val", "test"]:
            rs = [r["rules"][rule][split] for r in runs]
            print(f"   {rule:18s} {split:4s} n={ms([x['n'] for x in rs], '{:.0f}')}  gross={ms([x['gross_bps'] for x in rs], '{:+.1f}')}  net={ms([x['net_bps'] for x in rs], '{:+.1f}')}  t={ms([x['t'] for x in rs], '{:+.2f}')}")
    gp = [r["rules"].get("gated(val-tuned)", {}).get("params") for r in runs]
    print("   gated params per seed:", gp)
