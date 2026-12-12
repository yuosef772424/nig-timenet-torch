"""PURPOSE: Battery reports (and the check report) for the lab's token-LM runs: reads
    lab_runs/<run>/fold_*/preds.parquet plus 1 h candles, writes battery_report.txt, battery_profit.json and
    check_report.txt per run and SUMMARY.md.
TAGS: lab battery, lab runs, token lm, battery report, check report, run folder reader, deepseek lab, cli
PITFALLS: needs the candle folder (``--raw``, one ``<COIN>USDT.parquet`` per coin) because preds.parquet holds no
    label; no torch and no model are needed; VAL = folds 0-2, TEST = folds 3-6 pooled (see eval.token_lm_adapter),
    so VAL thresholds are fitted on other folds' models; ``--hold 5`` is the lab's 5-bar hold read from a 1-bar score
    (mu x 5, sd x sqrt 5: an iid reading); cost is charged PER SIDE (default the battery's 0.0008, taker; the lab's
    own book uses 0.0004, maker, pass ``--cost 0.0004``); the battery tables are written only with ``--tables``
    (about 10 MB a run).
SOURCE: new (owner 2026-12-12: battery reports for the lab's DeepSeek runs)

Usage: ``python -m nig_timenet_torch.workflow.lab_battery --runs <lab_runs> --raw <candles> --out <folder>
[--only name ...] [--hold 1] [--cost 0.0008] [--check] [--tables]``. Every run folder named tok* in ``--runs`` is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from nig_timenet_torch.eval.battery import full_battery, show
from nig_timenet_torch.eval.battery_lib import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.eval.token_lm_adapter import (
    load_run,
    price_panel,
    run_battery_table,
    run_kind,
    split_folds,
)
from nig_timenet_torch.eval.token_lm_check import check_numbers, check_report

__all__ = ["run_one", "main"]

PROFIT_JSON = "battery_profit.json"


def render(sections: dict) -> str:
    """The text of every section, in order, as ``eval.battery.show`` prints it."""
    lines: list[str] = []
    for s in sections.values():
        show(s, echo=lines.append)
    return "\n".join(lines) + "\n"


def _profit(sections: dict) -> dict:
    keep = {k: v for k, v in sections.items()
            if k.startswith("profit_") or k in ("verdict", "scorecard_verdict", "account")}
    return {k: {f: v[f] for f in ("title", "rows", "note", "stats", "best", "tradeable", "passed") if f in v}
            for k, v in keep.items()}


def run_one(run_dir, prices: pd.DataFrame, out_dir, *, hold: int = 1, cost: float = DEFAULT_COST_PER_SIDE,
            check: bool = False, tables: bool = False) -> dict:
    """The battery of one run folder into ``out_dir``; returns the sections (plus ``check`` text when asked)."""
    name = Path(run_dir).name
    kind = run_kind(name)
    preds = load_run(run_dir)
    table = run_battery_table(preds, prices, kind, hold=hold)
    val, test = split_folds(table)
    sections = full_battery(val, test, cost, 1, trim="best", drop_flat=True, account_books=None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds = [int(f) for f in sorted(preds["fold"].unique())]
    header = (f"# {name}  kind={kind}  hold={hold} bar(s) of 4 h  cost/side={cost:.4%}  "
              f"p_dir={table.attrs['p_dir_source']}\n"
              f"# VAL = folds {folds[:3]} ({len(val)} rows), TEST = folds {folds[3:]} ({len(test)} rows)\n")
    (out / "battery_report.txt").write_text(header + render(sections), encoding="utf-8")
    (out / PROFIT_JSON).write_text(json.dumps({"run": name, "kind": kind, "hold": hold, "cost_per_side": cost,
                                               **_profit(sections)}, indent=1, default=float), encoding="utf-8")
    if tables:
        val.to_parquet(out / "battery_table_val.parquet", index=False)
        test.to_parquet(out / "battery_table_test.parquet", index=False)
    result = {"sections": sections, "kind": kind}
    if check:
        text = check_report(preds, table, name=name, kind=kind)
        (out / "check_report.txt").write_text(text, encoding="utf-8")
        result["check"] = text
        result["numbers"] = check_numbers(preds, table)
    return result


def summary_row(name: str, res: dict) -> dict:
    """One row of the summary table from ``run_one``'s result (the check numbers are used when present)."""
    sec = res["sections"]
    acc = sec["account"].get("stats", {})
    row = {"run": name, "kind": res["kind"],
           "best_of_n_sharpe": sec["verdict"].get("best", {}).get("sharpe"),
           "best_of_n_name": sec["verdict"].get("best", {}).get("name"),
           "val_chosen_pass": sec["scorecard_verdict"].get("passed"),
           "model_cagr": acc.get("model", {}).get("cagr"), "timing_cagr": acc.get("breadth timing", {}).get("cagr"),
           "beats": ",".join(k for k, v in acc.get("beats", {}).items() if v) or "none"}
    n = res.get("numbers")
    if n:
        p = n["pooled"]
        pos = sum(1 for L in n["folds"].values() if L["ic"] > 0)
        row.update(ic=p["ic"], ic_lo=p["lo"], ic_hi=p["hi"], folds_pos=pos, n_folds=len(n["folds"]),
                   cov68=p["cov68"], ece=p["ece"], ce=p["ce"] if n["has_lp"] else None)
    return row


def summary_markdown(rows: list[dict], *, hold: int, cost: float) -> str:
    """The summary table of every run (one markdown line each)."""
    def f(v, spec):
        return "-" if v is None or (isinstance(v, float) and v != v) else format(v, spec)

    head = ("| run | kind | IC [95% CI] | folds IC>0 | cov68 | ECE | CE | best-of-N (TEST) Sharpe "
            "| VAL-chosen verdict | long book CAGR | breadth-timing CAGR | account beats |\n" + "|---" * 12 + "|")
    body = []
    for r in rows:
        ic = f"{f(r.get('ic'), '+.4f')} [{f(r.get('ic_lo'), '+.4f')}, {f(r.get('ic_hi'), '+.4f')}]"
        best = f"{f(r['best_of_n_sharpe'], '+.3f')} ({r['best_of_n_name']})"
        body.append(f"| {r['run']} | {r['kind']} | {ic} | {r.get('folds_pos', '-')}/{r.get('n_folds', '-')} "
                    f"| {f(r.get('cov68'), '.3f')} | {f(r.get('ece'), '.4f')} | {f(r.get('ce'), '.4f')} | {best} "
                    f"| {'PASS' if r['val_chosen_pass'] else 'fail'} | {f(r['model_cagr'], '+.1%')} "
                    f"| {f(r['timing_cagr'], '+.1%')} | {r['beats']} |")
    intro = (f"hold {hold} bar(s) of 4 h, cost {cost:.4%} per side. IC / cov68 / ECE / CE are the check's pooled "
             "numbers over all 7 folds; the battery columns are TEST = folds 3-6.\n\n")
    return intro + head + "\n" + "\n".join(body) + "\n"


def main(argv=None) -> int:
    """Run the battery over the lab's run folders; print one line per run."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--runs", required=True, help="the lab_runs folder (one folder per run, fold_*/preds.parquet)")
    ap.add_argument("--raw", help="folder of 1 h candle files <COIN>USDT.parquet (builds the label)")
    ap.add_argument("--prices", help="a saved 4 h price panel parquet (time, coin, close); instead of --raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="run folder names to read (default: every tok* folder)")
    ap.add_argument("--hold", type=int, default=1)
    ap.add_argument("--cost", type=float, default=DEFAULT_COST_PER_SIDE)
    ap.add_argument("--check", action="store_true", help="also write check_report.txt per run")
    ap.add_argument("--tables", action="store_true", help="also write the battery tables (large)")
    a = ap.parse_args(argv)
    if bool(a.raw) == bool(a.prices):
        ap.error("give exactly one of --raw and --prices")
    prices = pd.read_parquet(a.prices) if a.prices else price_panel(a.raw)
    runs = sorted(p for p in Path(a.runs).glob("tok*") if p.is_dir() and (a.only is None or p.name in a.only))
    if not runs:
        ap.error(f"no tok* run folder under {a.runs}")
    rows = []
    for r in runs:
        res = run_one(r, prices, Path(a.out) / r.name, hold=a.hold, cost=a.cost, check=a.check, tables=a.tables)
        rows.append(summary_row(r.name, res))
        v = res["sections"].get("verdict", {})
        print(f"{r.name:<30s} {res['kind']:<7s} verdict: {str(v.get('rows', [''])[0])[:100]}", flush=True)
    (Path(a.out) / "SUMMARY.md").write_text(summary_markdown(rows, hold=a.hold, cost=a.cost), encoding="utf-8")
    (Path(a.out) / "summary.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
