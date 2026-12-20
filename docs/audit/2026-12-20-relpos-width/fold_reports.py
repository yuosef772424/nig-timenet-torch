"""RELPOS / WIDE32 / SCALEDT reader (PREREGISTERED.md): one markdown report per FOLD and a summary against the rules.
Usage (on Colab, where the artifact is):
python fold_reports.py ARTIFACT_DIR OUT_DIR base=RUN_OUT relpos=RUN_OUT wide=RUN_OUT
scaled=RUN_OUT  (RUN_OUT = the arm's folder under .../rw-001/<arm>; the first arm named `base` is the control).

Per fold and arm (seed 0, the TEST table's close mean joined to the artifact's realised 2-bar return by timestamp and coin):
rank IC of mu with the realised return inside the timestamp (the same number for every arm, whatever its label's unit),
lean (share of mu > 0 minus the share of the arm's own label > 0), calibration slope (own label units: not comparable
across arms), and the top / bottom 20 % book: gross, net after 4 sides, share of times above the cost.
Arm C's
battery and panel files, when they exist, are named in its fold report. Reuses ``read_wf.score`` (BC1)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-17-balance-collapse"))
from read_wf import realised, score  # noqa: E402

FOLD = re.compile(r"fold_(\d+)_seed_(\d+)")
CENTRE = {"base": "median", "relpos": "median", "wide": "median", "scaled": None}  # the label's per-time centre
COST = 0.0032  # 4 sides x 8 bp
FILES = ("battery_report.txt", "battery_profit.json", "panel_report.md", "test_report.md")


def _decomp(run_out: Path) -> dict:
    path = run_out / "decomp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return {(r["fold"], r["seed"]): r for r in rows}


def main() -> None:
    artifact, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rets, scale = realised(artifact)
    res: dict[str, dict[int, dict]] = {}
    extra: dict[tuple[str, int], list[str]] = {}
    for spec in sys.argv[3:]:
        arm, run_out = spec.split("=", 1)
        decomp = _decomp(Path(run_out))
        for d in sorted(Path(run_out).glob("fold_*_seed_0")):
            if not (d / "test_table.parquet").exists():
                continue
            f = int(FOLD.fullmatch(d.name).group(1))
            row = score(pd.read_parquet(d / "test_table.parquet"), rets, scale, CENTRE[arm])
            row["best_epoch"] = decomp.get((f, 0), {}).get("best_epoch")
            res.setdefault(arm, {})[f] = row
            extra[(arm, f)] = [p.name for p in d.iterdir() if p.name in FILES]
    folds = sorted({f for a in res.values() for f in a})
    for f in folds:
        lines = [
            f"# Fold {f} (seed 0, TEST): RELPOS / WIDE32 / SCALEDT",
            "",
            "| arm | rows | IC | lean | slope | gross bp | net bp | times > cost | best epoch |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        base = res.get("base", {}).get(f)
        for arm, folds_of in res.items():
            r = folds_of.get(f)
            if r is None:
                continue
            b = r["book"]
            lines.append(
                f"| {arm} | {r['rows']} | {r['ic']:+.4f} | {r['up'] - r['up_label']:+.3f} | {r['slope']:+.3f} | "
                f"{b['gross'] * 1e4:+.1f} | {b['net'] * 1e4:+.1f} | {b['win_share']:.2f} | {r['best_epoch']} |"
            )
        if base:
            lines += [
                "",
                "Paired against the control (IC arm - base): "
                + ", ".join(f"{a} {res[a][f]['ic'] - base['ic']:+.4f}" for a in res if a != "base" and f in res[a]),
            ]
        for arm in res:
            if extra.get((arm, f)):
                lines.append(f"\n{arm}: files in its fold folder: {', '.join(extra[(arm, f)])}")
        (out / f"fold_{f}.md").write_text("\n".join(lines) + "\n")
    # the summary against the pre-registered rules
    s = ["# Summary against the rules (PREREGISTERED.md)", "", f"Folds read: {folds}", ""]
    base = res.get("base", {})
    for arm in res:
        fs = [f for f in folds if f in res[arm]]
        gross = np.array([res[arm][f]["book"]["gross"] for f in fs])
        s.append(
            f"- **{arm}**: mean IC {np.mean([res[arm][f]['ic'] for f in fs]):+.4f} over {len(fs)} folds; "
            f"gross above the 32 bp cost on {int((gross > COST).sum())} of {len(fs)} folds "
            f"(mean {gross.mean() * 1e4:+.1f} bp)"
        )
        if arm != "base" and base:
            both = [f for f in fs if f in base]
            d = np.array([res[arm][f]["ic"] - base[f]["ic"] for f in both])
            if len(d):
                verdict = "CANDIDATE" if d.mean() >= 0.004 and int((d > 0).sum()) >= 5 else "no gain by rule 1"
                s.append(
                    f"  - paired IC difference: mean {d.mean():+.4f}, above the control on {int((d > 0).sum())} of "
                    f"{len(d)} folds -> {verdict} (needs >= 5 folds read for a verdict)"
                )
    (out / "summary.md").write_text("\n".join(s) + "\n")
    print("\n".join(s))


if __name__ == "__main__":
    main()
