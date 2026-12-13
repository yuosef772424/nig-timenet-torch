"""PURPOSE: The trading bot: once per closed 4 h bar, read the ensemble's signal, add the bar's E5 cohort, net the open
    cohorts into targets, fit the leverage, plan and fill the orders, journal everything; paper, testnet or live.
TAGS: trading bot, e5 live, binance futures, cron, once per bar, kill switch, paper trading, testnet, journal, state
PITFALLS: ``live`` trades real money and needs both ``--mode live`` and the environment variable NIG_TRADE_LIVE=yes;
    keys only from BINANCE_API_KEY / BINANCE_API_SECRET; the state file (cohorts, start equity, halted flag) is the
    bot's memory: deleting it forgets the open cohorts (their positions stay on the exchange and are closed at the
    next run, since no cohort targets them); a bar already traded is not traded again; the kill switch closes every
    position and halts when the equity falls below ``kill_frac`` x the start equity (remove ``halted`` from the state
    to resume); signals are exploratory (rule C5): the backtest edge is small and was measured at maker cost.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.trade import book
from nig_timenet_torch.trade.binance import LIVE_URL, TESTNET_URL, Binance
from nig_timenet_torch.trade.execution import LiveVenue, PaperVenue, needed_leverage, plan_orders

__all__ = ["BotConfig", "load_state", "save_state", "decide", "run_cycle", "main"]

BAR = pd.Timedelta("4h")


@dataclass
class BotConfig:
    mode: str = "paper"              # paper | testnet | live
    model_dir: str = "model"
    state_file: str = "bot_state.json"
    journal: str = "bot_journal.jsonl"
    cache_dir: str = "candles"
    hold: int = 5                    # bars a cohort is held (the book's horizon)
    cut: float = 0.975               # percent-rank cut of the split book
    base_notional: float = 6.0       # USDT of a leg at w = 1
    max_leg: float = 30.0            # USDT cap of one leg (a coin whose minimum is above it is not traded)
    min_notional_pad: float = 1.05   # a leg is at least the symbol's minimum x this (rounding down stays above)
    use_model_size: bool = True      # w = clip(s_ref / s, 0.2, 5); False: every leg = base_notional
    s_window_bars: int = 180         # bars of the trailing s_ref (30 days of 4 h)
    margin_use: float = 0.5          # share of the equity the initial margin may use
    max_leverage: int = 20           # cap of the leverage the bot sets (cross margin)
    kill_frac: float = 0.5           # close all and halt below this share of the start equity
    paper_cash: float = 10.0
    maker_wait_s: float = 45.0
    maker_deadline_s: float = 900.0
    taker_fallback: bool = True
    delay_s: float = 90.0            # loop mode: seconds after the bar close before the cycle runs


def load_state(path) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"cohorts": []}


def save_state(path, state: dict) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)


def _journal(path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def decide(cfg: BotConfig, latest: pd.DataFrame, rows: pd.DataFrame, bar_time: pd.Timestamp,
           cohorts: list[book.Cohort], rules: dict, equity: float) -> dict:
    """The pure decision of one bar: {"cohorts": the open cohorts after this bar, "targets": USDT per symbol,
    "leverage": int, "new": this bar's legs, "notes": [why a leg was dropped]}. ``latest``: the newest bar's rows
    by coin (margin, difficulty); ``rows``: the trailing rows for s_ref."""
    notes = []
    open_ = book.expire(cohorts, bar_time, BAR, cfg.hold)
    sides = book.split_sides(latest["margin"], cfg.cut)
    s_ref = float(np.exp(rows["difficulty"].astype(float)).mean())
    w = book.model_weights(latest["difficulty"], s_ref) if cfg.use_model_size else latest["margin"] * 0 + 1.0
    notionals = {}
    for coin, s in sides.items():
        if s == 0:
            continue
        r = rules.get(coin)
        if r is None or not r.trading:
            notes.append(f"{coin}: not tradable on the exchange")
            continue
        floor = r.min_notional * cfg.min_notional_pad
        if floor > cfg.max_leg:
            notes.append(f"{coin}: its minimum {r.min_notional} USDT is above max_leg {cfg.max_leg}")
            continue
        notionals[coin] = book.leg_notional(float(w[coin]), cfg.base_notional, floor, cfg.max_leg)
    with_new = book.add_cohort(open_, str(bar_time), sides, notionals)
    targets = book.net_targets(with_new)
    gross = sum(abs(v) for v in targets.values())
    if gross > equity * cfg.margin_use * cfg.max_leverage:
        notes.append(f"gross {gross:.2f} USDT does not fit {cfg.max_leverage}x of {cfg.margin_use:.0%} of the equity "
                     f"{equity:.2f}: this bar's cohort is not added")
        with_new = open_
        targets = book.net_targets(open_)
        gross = sum(abs(v) for v in targets.values())
    lev = needed_leverage(gross, equity, cfg.margin_use, cfg.max_leverage)
    new = [c.to_json() for c in with_new if c.entry == str(bar_time)]
    return {"cohorts": with_new, "targets": targets, "leverage": lev, "new": new, "notes": notes, "s_ref": s_ref,
            "gross": gross, "margins": latest["margin"].round(4).to_dict()}


def _venue(cfg: BotConfig, state: dict):
    if cfg.mode == "paper":
        return PaperVenue(Binance(LIVE_URL, key="", secret=""), state.setdefault("paper", {}), cfg.paper_cash)
    if cfg.mode == "live" and os.environ.get("NIG_TRADE_LIVE") != "yes":
        raise SystemExit("live mode trades real money: set NIG_TRADE_LIVE=yes to confirm")
    api = Binance(TESTNET_URL if cfg.mode == "testnet" else LIVE_URL)
    if not api.has_keys:
        raise SystemExit("set BINANCE_API_KEY and BINANCE_API_SECRET in the environment")
    api.check_one_way()
    return LiveVenue(api, cfg.maker_wait_s, cfg.maker_deadline_s, cfg.taker_fallback)


def run_cycle(cfg: BotConfig, signal_fn, venue, state: dict, log=print) -> dict:
    """One bar: ``signal_fn()`` -> the ``signals.predict`` dict. Returns the journal record (also stored in state)."""
    if state.get("halted"):
        log(f"halted: {state['halted']}; remove 'halted' from {cfg.state_file} to resume")
        return {"skipped": "halted"}
    sig = signal_fn()
    bar_time = pd.Timestamp(sig["time"])
    if state.get("last_bar") == str(bar_time):
        log(f"bar {bar_time} already traded")
        return {"skipped": "bar already traded", "bar": str(bar_time)}
    rules, prices, equity = venue.rules(), venue.prices(), venue.equity()
    state.setdefault("start_equity", equity)
    rec = {"bar": str(bar_time), "clock": str(pd.Timestamp.now(tz="UTC")), "equity": equity, "mode": cfg.mode}
    if equity < cfg.kill_frac * state["start_equity"]:
        orders, skipped = plan_orders({}, venue.positions(), prices, rules)
        rec.update(kill=True, fills=[f.to_json() for f in venue.execute(orders, rules)], skipped=skipped)
        state["halted"] = f"equity {equity:.2f} < {cfg.kill_frac} x start {state['start_equity']:.2f} at {bar_time}"
        state["cohorts"] = []
        log(state["halted"])
        return rec
    cohorts = [book.Cohort(**c) for c in state.get("cohorts", [])]
    d = decide(cfg, sig["latest"], sig["rows"], bar_time, cohorts, rules, equity)
    for sym in d["targets"]:
        if state.setdefault("leverage", {}).get(sym) != d["leverage"]:
            venue.set_leverage(sym, d["leverage"])
            state["leverage"][sym] = d["leverage"]
    orders, skipped = plan_orders(d["targets"], venue.positions(), prices, rules, cfg.max_leg)
    fills = venue.execute(orders, rules)
    state["cohorts"] = [c.to_json() for c in d["cohorts"]]
    state["last_bar"] = str(bar_time)
    rec.update({k: d[k] for k in ("new", "targets", "leverage", "notes", "s_ref", "gross", "margins")},
               orders=len(orders), skipped=skipped, fills=[f.to_json() for f in fills],
               equity_after=venue.equity())
    legs = [(c["coin"], c["side"]) for c in d["new"]]
    log(f"bar {bar_time}: equity {equity:.4f} -> {rec['equity_after']:.4f}, new {legs}, {len(orders)} orders, "
        f"leverage {d['leverage']}, notes {d['notes']}")
    return rec


def _signal_fn(cfg: BotConfig):
    from nig_timenet_torch.trade.signals import CandleCache, Ensemble, predict
    ens = Ensemble.load(cfg.model_dir)
    cache = CandleCache(cfg.cache_dir)

    def fn():
        frames, errors = cache.update(ens.coins, ens.settings.source.interval)
        if errors:
            raise RuntimeError(f"candle errors: {errors}")
        return predict(ens, frames, last_n=cfg.s_window_bars)
    return fn


def _once(cfg: BotConfig, signal_fn) -> dict:
    state = load_state(cfg.state_file)
    venue = _venue(cfg, state)
    try:
        rec = run_cycle(cfg, signal_fn, venue, state)
    except Exception as e:                                # journal the failure, keep the state as it was
        rec = {"error": f"{type(e).__name__}: {str(e)[:500]}", "clock": str(pd.Timestamp.now(tz="UTC"))}
        print(rec["error"])
    save_state(cfg.state_file, state)
    _journal(cfg.journal, rec)
    return rec


def _sleep_to_next_bar(delay_s: float) -> None:
    now = pd.Timestamp.now(tz="UTC")
    nxt = now.floor("4h") + BAR + pd.Timedelta(seconds=delay_s)
    if now < now.floor("4h") + pd.Timedelta(seconds=delay_s):
        nxt = now.floor("4h") + pd.Timedelta(seconds=delay_s)
    time.sleep(max(1.0, (nxt - now).total_seconds()))


def main(argv=None) -> None:
    """``python -m nig_timenet_torch.trade.bot [--config bot.json] [--mode paper|testnet|live] [--once | --loop]``;
    every BotConfig field can be given in the JSON file or as ``--set name=value``."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config")
    ap.add_argument("--mode", choices=("paper", "testnet", "live"))
    ap.add_argument("--set", action="append", default=[], dest="sets")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true", help="run the cycle of the newest closed bar and exit (cron)")
    g.add_argument("--loop", action="store_true", help="run forever, one cycle per 4 h bar")
    a = ap.parse_args(argv)
    raw = json.loads(Path(a.config).read_text()) if a.config else {}
    types = {f.name: f.type for f in fields(BotConfig)}
    for kv in a.sets:
        k, v = kv.split("=", 1)
        raw[k] = v
    for k, v in list(raw.items()):
        if k not in types:
            raise SystemExit(f"unknown setting {k!r}; known: {sorted(types)}")
        t = types[k]
        raw[k] = (v if not isinstance(v, str) else
                  (v.lower() in ("1", "true", "yes") if t in (bool, "bool") else
                   int(v) if t in (int, "int") else float(v) if t in (float, "float") else v))
    if a.mode:
        raw["mode"] = a.mode
    cfg = BotConfig(**raw)
    print(f"config: {json.dumps(asdict(cfg))}")
    fn = _signal_fn(cfg)
    if not a.loop:
        _once(cfg, fn)
        return
    while True:
        _sleep_to_next_bar(cfg.delay_s)
        _once(cfg, fn)


if __name__ == "__main__":
    main()

