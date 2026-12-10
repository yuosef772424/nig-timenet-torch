"""Round 13: one compact line per (arm, variant, k, seed) from the cap_*.jsonl files. Usage: python real_cap_summary.py DIR"""
import glob
import json
import sys

for f in sorted(glob.glob(sys.argv[1] + "/cap_*.jsonl")):
    name = f.split("/")[-1][4:-6]
    for line in open(f):
        r = json.loads(line)
        rb, dm, rg, d = r["relative_book"], r["relative_day_maker"], r["regression"], r["decision"]
        print(json.dumps({
            "run": name, "seed": r["seed"], "n": rb["n"], "P": r["P_concurrent"],
            "chk_abs08": round(r["check0"]["abs_net_per_trade_0.08_pct"], 4),
            "absg": round(rb["absolute_gross_per_trade_pct"], 3), "relg": round(rb["gross_per_trade_pct"], 3),
            "relnet_mk": round(rb["net_per_trade_maker_pct"], 3), "relnet08": round(rb["net_per_trade_0.08_pct"], 3),
            "day_mk": round(dm["mean_day_pct"], 4), "ci": [round(x, 4) for x in dm["ci90_pct"]],
            "day_P20": round(r.get("relative_day_maker_common_P20_mean_pct", float("nan")), 4),
            "pos": round(dm["share_days_pos"], 2), "b10": None if dm["best10_share_of_total"] is None else round(dm["best10_share_of_total"], 2),
            "no5": round(dm["mean_day_without_best5pct_pct"], 4),
            "pa": r["placebo_a_random_coins"]["share_below_model"], "pb": r["placebo_b_random_side"]["share_below_model"],
            "alpha": round(rg["alpha_day_pct"], 4), "aci": [round(x, 4) for x in rg["alpha_ci90_pct"]], "r2": None if rg["r2"] is None else round(rg["r2"], 2),
            "dec": [int(v) for v in d.values()],
        }))
