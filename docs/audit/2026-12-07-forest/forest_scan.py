"""Inventory and digest of the past runs on Drive (owner 2026-12-07: "explore the forest of models and their
reports, find what is positive in each and why, even when it failed or is biased"). Read only.
For every run folder under the roots: its file count and kinds, the config keys that name the model, and the lines of
its reports that carry a result (IC, verdict, profit against always-up / shuffled, net, Sharpe, bias, calibration).
Resumable: OUT/runs.jsonl gets one line per run as it is read; a run already there is skipped, and a run whose
folder errors (a dropped Drive mount) is retried on the next call. OUT/digest.md is rewritten from runs.jsonl.
Usage: forest_scan.py OUT ROOT [ROOT ...]"""
import json
import os
import re
import sys
from collections import Counter

KEYS = ("arch", "encoder", "model", "kind", "loss", "cross_input", "cross_section_loss", "horizon", "horizons",
        "target", "targets", "top_coins", "coins", "epochs", "lr", "artifact", "interval", "timeframe", "timeframes",
        "seeds", "window", "lookback", "preset", "heads", "objective")
CONFIGS = ("manifest.json", "config.json", "job.json", "run_config.json", "settings.json", "resolved_config.json")
REPORTS = ("rolling_summary.md", "panel_report.md", "gate_report.md", "health_report.md", "reading_report.txt",
           "latest_report.md", "legacy_report.md", "bundle_summary.md", "battery_report.txt", "deep_side_report.txt",
           "error_map_report.txt", "report.md", "summary.md", "README.md")
HIT = re.compile(r"(?i)(\bic\b|rank|verdict|tradab|always|shuffl|random|net|sharpe|profit|pf\b|hit|accura|calib|"
                 r"bias|p\(p_dir|anti|coward|fold|pooled|mean|t-profit|neutral|gate|pass|fail|edge|return)")


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def config_keys(path):
    try:
        d = flat(json.load(open(path)))
    except (OSError, ValueError) as e:
        return {"_error": str(e)[:80]}
    keep = {}
    for k, v in d.items():
        if k.split(".")[-1] in KEYS and (not isinstance(v, (list, dict)) or len(json.dumps(v)) < 120):
            keep[k] = v
    return keep


def report_lines(path, limit=60):
    try:
        text = open(path, errors="replace").read(200_000)
    except OSError as e:
        return [f"_error {e}"[:100]]
    lines = [ln.rstrip()[:220] for ln in text.splitlines() if ln.strip()]
    head = lines[:6]
    hits = [ln for ln in lines[6:] if HIT.search(ln)]
    return (head + hits)[:limit]


def scan(run):
    files, kinds = [], Counter()
    for root, dirs, names in os.walk(run):
        if root[len(run):].count(os.sep) >= 4:
            dirs[:] = []
        dirs.sort()
        for n in names:
            files.append(os.path.join(root, n)[len(run) + 1:])
            kinds[os.path.splitext(n)[1] or n] += 1
    cfg = {}
    for rel in files:
        if rel.split("/")[-1] in CONFIGS and len(cfg) < 2:
            cfg[rel] = config_keys(os.path.join(run, rel))
    reps = {}
    by_name = {}
    for rel in files:          # the shallowest copy of each report name, plus up to 2 more for per-fold reports
        by_name.setdefault(rel.split("/")[-1], []).append(rel)
    for name in REPORTS:
        for rel in sorted(by_name.get(name, []), key=lambda r: (r.count("/"), r))[:3]:
            reps[rel] = report_lines(os.path.join(run, rel), 40 if name == "battery_report.txt" else 30)
    for rel in sorted(by_name.get("battery_profit.json", []), key=lambda r: (r.count("/"), r))[:2]:
        try:
            v = json.load(open(os.path.join(run, rel))).get("verdict", {})
            reps[rel] = [str(r).strip()[:220] for r in v.get("rows", [])][:6]
        except (OSError, ValueError) as e:
            reps[rel] = [f"_error {e}"[:100]]
    return {"n_files": len(files), "kinds": dict(kinds.most_common(8)), "mtime": os.path.getmtime(run),
            "top": sorted(os.listdir(run))[:25], "config": cfg, "reports": reps,
            "other_reports": sorted({f.split("/")[-1] for f in files if f.endswith((".md", ".txt"))}
                                    - set(REPORTS))[:25]}


def main(out, *roots):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "runs.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(ln)["run"] for ln in open(path) if ln.strip()}
    errors = 0
    for r in roots:
        for d in sorted(os.listdir(r)):
            p = os.path.join(r, d)
            if p in done or d.startswith("logs") or not os.path.isdir(p):
                continue
            try:
                row = {"run": p, **scan(p)}
            except OSError as e:
                errors += 1
                print(f"ERR {p} {e}", flush=True)
                continue
            with open(path, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(p, row["n_files"], len(row["reports"]), flush=True)
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    with open(os.path.join(out, "digest.md"), "w") as f:
        for v in sorted(rows, key=lambda x: x["mtime"]):
            f.write(f"\n#### {v['run']}  files {v['n_files']} {v['kinds']}\n")
            for k, c in v["config"].items():
                f.write(f"- cfg {k}: {json.dumps(c)[:600]}\n")
            for k, lines in v["reports"].items():
                f.write(f"- {k}\n" + "".join(f"    {ln}\n" for ln in lines))
            if v["other_reports"]:
                f.write(f"- other {v['other_reports']}\n")
    print("DONE", len(rows), "errors", errors, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
