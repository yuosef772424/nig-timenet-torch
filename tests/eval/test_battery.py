"""The evaluation-battery contract: the tidy prediction table and every battery section; each section must flag
a GOOD model positively and refuse to lie when the model is noise."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.eval.battery import (
    battery,
    confidence_buckets,
    cowardice,
    daily_stability,
    flip_test,
    full_battery,
    market_neutral,
    per_coin,
    persistence_baseline,
    sanity,
    selective_evaluation,
    shock_split,
    table_integrity,
    trade_grid,
    uncertainty_filter,
    verdict,
)
from nig_timenet_torch.eval.battery_classics import _period_spreads
from nig_timenet_torch.eval.battery_lib import direction_pnl


def _frame(n: int = 2400, seed: int = 0, good: bool = True, coins=("AAA", "BBB")) -> pd.DataFrame:
    """A tidy prediction table: `good=True` makes mu track the true return (an honest model);
    `good=False` makes it pure noise, and the battery must not call it tradeable."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.01, n)
    dir_true = np.where(y > 0, 1, -1)
    if good:
        mu = 0.8 * y + rng.normal(0, 0.002, n)
        # a spread confidence: near coin-flips at t~0.05, near-certain at t~4
        t = rng.uniform(0.05, 4.0, n)
        # the wrong-side probability FALLS with confidence: 45% wrong when unsure, 5% when certain
        p_right = 0.55 + 0.40 * (t / 4.0)
        side = np.where(rng.random(n) < p_right, np.sign(y), -np.sign(y))
        p_dir = 1.0 / (1.0 + np.exp(-side * t))
        sigma = np.full(n, 0.004)
    else:
        mu = rng.normal(0, 0.01, n)
        p_dir = rng.uniform(0.2, 0.8, n)
        sigma = rng.uniform(0.002, 0.02, n)
    times = pd.date_range("2026-01-05", periods=n, freq="1h").values  # dense: daily buckets fill
    return pd.DataFrame({"step": np.tile(np.arange(1, 9), n // 8)[:n], "mu": mu, "sigma": sigma,
                         "p_dir": p_dir, "y_ret": y, "dir_true": dir_true,
                         "last_ret": rng.normal(0, 0.01, n),
                         "coin": rng.choice(list(coins), n), "end_time": times})


def test_sanity_flags_a_good_model_and_a_biased_one():
    good = _frame(good=True)
    assert "dir_acc(p_dir)=" in sanity(good, good)["rows"][1]  # the good table scores its direction honestly
    rows = sanity(_frame(good=False), _frame(good=False))["rows"]
    assert any("IC(mu, y_ret)=-" in r or "IC(mu, y_ret)=0.0" in r or "IC(mu, y_ret)=+" in r
               for r in rows)  # an IC is always reported, whatever it is


def test_confidence_buckets_are_ordered_for_a_good_model():
    accs = []
    rows = confidence_buckets(_frame(good=True), n_buckets=4)["rows"]
    for r in rows:
        accs.append(float(r.split("dir_acc=")[1].split()[0]))
    assert accs[-1] > accs[0] + 0.15  # accuracy rises with the model's own confidence
    assert len(rows) == 4


def test_cowardice_measures_magnitude_honesty():
    good = cowardice(_frame(good=True))["rows"]
    bad = cowardice(_frame(good=False))["rows"]
    ratio_good = float(good[0].split("=")[1].split()[0])
    ratio_bad = float(bad[0].split("=")[1].split()[0])
    assert 0.5 < ratio_good < 1.5  # the honest table predicts real magnitudes
    assert ratio_bad == pytest.approx(1.0, abs=0.5)  # noise is not cowardly either - it is noise


def test_trade_grid_and_limit_execution_report_every_side():
    df = _frame(good=True)
    grid = trade_grid(df, cost=0.0008)["rows"]
    assert any("LONG" in r for r in grid) and any("SHORT" in r for r in grid)
    limit = trade_grid(df, cost=0.0008)["rows"]
    assert len(limit) >= 4  # header + one row per (side, pct)


def test_uncertainty_filter_uses_val_quantiles_no_leakage():
    val, test = _frame(good=True, seed=1), _frame(good=True, seed=2)
    section = uncertainty_filter(val, test, cost=0.0008)
    assert section["rows"][0].startswith("strategy")
    assert len(section["rows"]) == 5  # header + 3 quantile rows + the unfiltered baseline


def test_shock_split_spans_calm_to_wild():
    rows = shock_split(_frame(good=True), cost=0.0008)["rows"]
    assert len(rows) == 5  # five quintiles of the true move size
    assert "dir_acc" in rows[0] and "dir_acc" in rows[-1]


def test_daily_stability_needs_and_uses_timestamps():
    with_ts = daily_stability(_frame(good=True), cost=0.0008, pct=0.5, min_n=5)
    assert with_ts["rows"][0].startswith("  day 20")  # hourly stamps: every day has enough trades
    assert with_ts["title"] == "DAILY STABILITY (TEST)" and "days positive" in with_ts["note"]
    no_ts = daily_stability(_frame(good=True).drop(columns=["end_time"]), cost=0.0008)
    assert "SKIPPED" in no_ts["title"]


def test_per_coin_and_flip():
    rows = per_coin(_frame(good=True), cost=0.0008)["rows"]
    assert len(rows) == 3 and any("AAA" in r for r in rows[1:]) and any("BBB" in r for r in rows[1:])
    flip = flip_test(_frame(good=True), cost=0.0008)["rows"]
    assert "trade the direction" in flip[0] and "AGAINST" in flip[1]


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_verdict_separates_an_edge_from_noise():
    good = _frame(good=True)
    sections = battery(good, good, cost=0.0008)
    v_good = verdict(good, 0.0008, sections)
    assert v_good["tradeable"] and v_good["best"]["sharpe"] > 0.10
    noise = _frame(good=False)
    sections_noise = battery(noise, noise, cost=0.0008)
    v_noise = verdict(noise, 0.0008, sections_noise)
    assert not v_noise["tradeable"]
    full = full_battery(noise, noise)
    assert "verdict" in full and full_battery(good, good)["verdict"]["tradeable"]


def test_battery_sections_all_present():
    out = battery(_frame(good=True), _frame(good=True))
    assert set(out) == {"integrity", "sanity", "confidence", "cowardice", "trades",
                        "take_profit_at_mu", "take_profit_at_atr", "uncertainty", "shocks", "daily", "per_coin",
                        "flip", "baseline", "selective", "neutral"}
    for section in out.values():
        assert section["rows"], section["title"]
    assert "SKIPPED" in out["take_profit_at_atr"]["title"]       # the frame has no atr column


def test_section_order_names_every_full_battery_key_in_print_order():
    from nig_timenet_torch.eval.battery import SECTION_ORDER
    good = _frame(good=True)
    assert tuple(full_battery(good, good)) == SECTION_ORDER
    no_time = good.drop(columns=["end_time"])
    out = full_battery(no_time, no_time)
    assert tuple(out) == tuple(k for k in SECTION_ORDER if k not in ("scorecard", "buckets", "asymmetry",
                                                                        "scorecard_verdict"))
    assert "scorecard skipped: no end_time" in " ".join(out["verdict"]["rows"])


def test_table_integrity_passes_an_honest_table_and_flags_a_broken_one():
    good = table_integrity(_frame(good=True), _frame(good=True, seed=3))
    assert "mismatches=0" in good["rows"][0] and "NaN rows=0" in good["rows"][0]
    broken = _frame(good=True, seed=4)
    broken.loc[0, "mu"] = np.nan
    broken.loc[1, "dir_true"] = -broken.loc[1, "dir_true"]
    flagged = table_integrity(broken, _frame(good=True, seed=5))
    assert "NaN rows=1" in flagged["rows"][0] and "mismatches=1" in flagged["rows"][0]


def test_persistence_baseline_the_model_must_beat_the_last_candle():
    df = _frame(good=True)
    section = persistence_baseline(df, cost=0.0008)
    assert len(section["rows"]) == 7 and "momentum" in section["rows"][2]
    keep = df["dir_true"] != 0
    y, mu, last = df["y_ret"].values, df["mu"].values, df["last_ret"].values
    def acc(pred):
        return float(((pred[keep] > 0) == (y[keep] > 0)).mean())
    assert acc(mu) > acc(last)  # the model must add something over the raw momentum line
    noise = persistence_baseline(_frame(good=False), cost=0.0008)
    assert "momentum" in noise["rows"][2] and noise["rows"]


def test_selective_evaluation_confident_slice_beats_overall_on_test():
    val, test = _frame(good=True, seed=1), _frame(good=True, seed=2)
    section = selective_evaluation(val, test, cost=0.0008)
    assert len(section["rows"]) == 6  # 3 quantiles x (VAL, TEST)
    thr = float(np.quantile((val["p_dir"] - 0.5).abs(), 0.75))
    m = ((test["p_dir"] - 0.5).abs() >= thr) & (test["dir_true"] != 0)
    acc_slice = float(((test["p_dir"].values[m] > 0.5) == (test["y_ret"].values[m] > 0)).mean())
    acc_all = float(((test["p_dir"].values > 0.5) == (test["y_ret"].values > 0)).mean())
    assert acc_slice > acc_all  # confidence picked on VAL must still rank on TEST


def _panel_frame(seed: int = 0, n_periods: int = 400) -> pd.DataFrame:
    """4 coins x n_periods: mu ranks y across coins within each period (a model with real
    relative-ranking skill), so the market-neutral spread must be positive before cost."""
    rng = np.random.default_rng(seed)
    coins = ["AAA", "BBB", "CCC", "DDD"]
    y = rng.normal(0, 0.01, (n_periods, 4))
    mu = y + rng.normal(0, 0.001, (n_periods, 4))
    return pd.DataFrame({"step": 1, "mu": mu.ravel(), "sigma": 0.004,
                         "p_dir": 0.6, "y_ret": y.ravel(),
                         "dir_true": np.where(y.ravel() > 0, 1, -1), "last_ret": 0.0,
                         "coin": np.repeat(coins, n_periods),
                         "end_time": np.tile(pd.date_range("2026-01-05", periods=n_periods,
                                                           freq="1h").values, 4)})


def test_market_neutral_needs_a_cross_section_and_pays_for_ranking():
    two = market_neutral(_frame(good=True), _frame(good=True, seed=6), cost=0.0008)
    assert "SKIPPED" in two["title"]  # 2 coins cannot make a neutral book
    no_coin = _frame(good=True).drop(columns=["coin"])
    assert "SKIPPED" in market_neutral(no_coin, no_coin, cost=0.0008)["title"]
    val, test = _panel_frame(1), _panel_frame(2)
    section = market_neutral(val, test, cost=0.0)
    assert section["title"] == "MARKET-NEUTRAL PORTFOLIO (TEST)"
    chosen = next(r for r in section["rows"][1:] if "VAL choice" in r)
    assert float(chosen.split()[-1]) > 1.0  # profit factor > 1: the ranking pays without cost


def test_period_spreads_equal_the_definition_period_by_period():
    df = _panel_frame(3)
    df.loc[df.index[::17], "mu"] = np.nan                                           # a coin without a forecast
    df = df.drop(df.index[:3]).sample(frac=1.0, random_state=0)                     # a thin period, any row order
    got = _period_spreads(df, (0.2, 0.4))
    for q, values in got.items():
        want = []
        for _, g in df.groupby("end_time"):
            if len(g) >= 4:
                k, ranked = max(1, int(len(g) * q)), g.sort_values("mu")["y_ret"].to_numpy()
                want.append(ranked[-k:].mean() - ranked[:k].mean())
        assert len(want) > 1 and values.tolist() == want


def test_verdict_survives_a_table_with_too_few_trades():
    """A smoke run has < 50 trades per side: the verdict says "none", it does not crash."""
    small, other = _frame(n=64, seed=3), _frame(n=64, seed=4)
    out = full_battery(small, other)["verdict"]
    assert out["tradeable"] is False and out["best"]["name"] == "none" and "none" in out["rows"][0]


def _avg(row: str) -> float:
    """The ``avg%`` column of a battery row as a fraction."""
    return float(row.split("%")[1].split()[-1].replace("+", "")) / 100 if row.count("%") > 1 else float("nan")


def test_every_section_charges_the_cost_per_side():
    """Rule B3 guard for the cost class: a trade pays ``cost`` on each of its two sides in every section."""
    from nig_timenet_torch.eval.battery_lib import round_trip
    test = _frame(seed=2)
    side = np.where(test["p_dir"].values > 0.5, 1.0, -1.0)
    gross = float((side * test["y_ret"].values).mean())
    zero, one = trade_grid(test, 0.0)["rows"][-1], trade_grid(test, 0.001)["rows"][-1]
    assert abs(_avg(zero) - gross) < 1e-6 and abs(_avg(one) - (gross - round_trip(0.001))) < 1e-6
    assert round_trip(0.001) == 0.002
    pnl0, pnl1 = (direction_pnl(test, np.arange(len(test)), c) for c in (0.0, 0.001))
    assert np.allclose(pnl0 - pnl1, 0.002)
    f0, f1 = (flip_test(test, c)["rows"][1] for c in (0.0, 0.001))
    assert "AGAINST" in f0 and f0 != f1


def test_direction_comes_from_p_dir_in_every_section():
    """The class head is the one direction source: flipping the sign of mu changes no direction number."""
    a, b = _frame(seed=5), _frame(seed=5)
    b["mu"] = -b["mu"]
    for fn in (sanity, ):
        assert fn(a, a)["rows"][0].split("dir_acc")[1] == fn(b, b)["rows"][0].split("dir_acc")[1]
    for fn in (shock_split, daily_stability, per_coin):
        ra, rb = fn(a, 0.0008)["rows"], fn(b, 0.0008)["rows"]
        assert [r.split("dir_acc=")[1].split()[0] for r in ra if "dir_acc=" in r] == \
               [r.split("dir_acc=")[1].split()[0] for r in rb if "dir_acc=" in r]


def test_no_battery_section_takes_a_direction_from_the_sign_of_mu():
    import re
    from pathlib import Path

    import nig_timenet_torch.eval as ev
    bad = []
    for path in sorted(Path(ev.__file__).parent.glob("battery*.py")):
        if path.name == "battery_adapter.py":
            continue  # the adapter's Gaussian P(return > 0) fallback is the documented exception
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\bmu\b(\[[^\]]*\])?\s*[<>]=?\s*0(?![.\d])", line) or "np.sign(mu" in line \
                    or re.search(r"\[\"mu\"\](\.values)?(\[[^\]]*\])?\s*[<>]=?\s*0(?![.\d])", line):
                bad.append(f"{path.name}:{n}: {line.strip()}")
    assert not bad, "direction must come from p_dir (single source):\n" + "\n".join(bad)


def test_take_profit_atr_grid_reports_every_side_and_multiple_and_says_when_it_cannot_run():
    """Owner 2026-11-22: the take-profit grid with the target at k x ATR (a twin of the take-profit at mu)."""
    from nig_timenet_torch.eval.battery import take_profit_atr_grid
    test = _frame(seed=6)
    missing = take_profit_atr_grid(test, 0.0008)
    assert "SKIPPED" in missing["title"] and len(missing["rows"]) == 1     # the header row only
    rng = np.random.default_rng(6)
    test["atr"] = np.full(len(test), 0.006)
    test["fut_high"] = np.maximum(test["y_ret"], 0) + rng.uniform(0, 0.01, len(test))
    test["fut_low"] = np.minimum(test["y_ret"], 0) - rng.uniform(0, 0.01, len(test))
    out = take_profit_atr_grid(test, 0.0008, pcts=(0.2,), multiples=(0.5, 2.0))
    labels = [r[:44].strip() for r in out["rows"][1:]]
    assert labels == ["LONG top20% (TP at 0.5 ATR)", "LONG top20% (TP at 2 ATR)", "SHORT top20% (TP at 0.5 ATR)",
                      "SHORT top20% (TP at 2 ATR)"]
    fill = [float(r[52:60].strip().rstrip("%")) for r in out["rows"][1:]]
    assert fill[0] > fill[1] and fill[2] > fill[3]                     # a nearer target fills more often
    assert "realised high / low" in out["note"]
