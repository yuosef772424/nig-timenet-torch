"""trade/: the E5 book logic, the order plan, the leverage, the Binance signature and one paper bot cycle."""

import pandas as pd
import pytest

from nig_timenet_torch.trade import book
from nig_timenet_torch.trade.binance import Binance, BinanceError, SymbolRules, round_step, sign
from nig_timenet_torch.trade.bot import BotConfig, decide, run_cycle
from nig_timenet_torch.trade.execution import LiveVenue, Order, PaperVenue, needed_leverage, plan_orders

COINS = [f"C{i:02d}USDT" for i in range(23)]


def test_split_sides_picks_one_long_and_one_short_on_23_coins():
    m = pd.Series([0.01 * (i - 11) for i in range(23)], index=COINS)
    s = book.split_sides(m)
    assert s[COINS[-1]] == 1 and s[COINS[0]] == -1 and int((s != 0).sum()) == 2


def test_split_sides_needs_the_right_sign():
    m = pd.Series([0.1 + 0.01 * i for i in range(23)], index=COINS)        # every margin > 0: no short
    s = book.split_sides(m)
    assert s.sum() == 1 and (s >= 0).all()


def test_model_weights_clip_and_direction():
    w = book.model_weights(pd.Series([0.0, 10.0, -10.0], index=list("abc")), s_ref=1.0)
    assert w["a"] == 1.0 and w["b"] == 0.2 and w["c"] == 5.0


def test_cohorts_expire_after_hold_bars_and_net():
    bar = pd.Timedelta("4h")
    t0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    c = book.add_cohort([], str(t0), pd.Series({"A": 1, "B": -1, "C": 0}), {"A": 6.0, "B": 7.0, "C": 9.0})
    c = book.add_cohort(c, str(t0 + bar), pd.Series({"A": 1, "B": 0}), {"A": 5.0})
    c = book.add_cohort(c, str(t0 + bar), pd.Series({"A": 1}), {"A": 5.0})          # same bar twice: ignored
    assert book.net_targets(c) == {"A": 11.0, "B": -7.0}
    assert book.net_targets(book.expire(c, t0 + 4 * bar, bar, 5)) == {"A": 11.0, "B": -7.0}
    assert book.net_targets(book.expire(c, t0 + 5 * bar, bar, 5)) == {"A": 5.0}
    assert book.expire(c, t0 + 6 * bar, bar, 5) == []


def test_round_step_rounds_down():
    assert round_step(1.2399, 0.01) == 1.23
    assert round_step(0.3, 0.1) == 0.3
    assert round_step(7, 0) == 7


def test_signature_matches_binance_documentation_example():
    secret = "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j"
    query = ("symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1&recvWindow=5000"
             "&timestamp=1499827319559")
    assert sign(query, secret) == "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"


RULES = {"AUSDT": SymbolRules("AUSDT", 0.001, 0.1, 0.1, 5.0, True),
         "BUSDT": SymbolRules("BUSDT", 0.01, 0.01, 0.01, 5.0, True),
         "BTCUSDT": SymbolRules("BTCUSDT", 0.1, 0.001, 0.001, 100.0, True)}
PRICES = {"AUSDT": 2.0, "BUSDT": 50.0, "BTCUSDT": 50000.0}


def test_plan_opens_closes_and_flips():
    orders, skipped = plan_orders({"AUSDT": 6.0, "BUSDT": -6.0}, {"BUSDT": 0.2}, PRICES, RULES)
    assert orders[0] == Order("BUSDT", "SELL", 0.2, True)            # the flip: close first, reduce-only
    assert Order("AUSDT", "BUY", 3.0, False) in orders
    assert Order("BUSDT", "SELL", 0.12, False) in orders
    assert skipped == {}


def test_plan_skips_openings_below_min_notional_but_always_reduces():
    orders, skipped = plan_orders({"BTCUSDT": 10.0, "AUSDT": 1.0}, {"AUSDT": 3.0}, PRICES, RULES, max_open=30.0)
    assert "BTCUSDT" in skipped                                         # its smallest order is 100 USDT > 30
    assert orders == [Order("AUSDT", "SELL", 2.5, True)]                # 1 USDT target: reduce 3.0 -> 0.5


def test_plan_rounds_an_opening_up_to_the_minimum_when_the_step_is_coarse():
    rules = {"UNIUSDT": SymbolRules("UNIUSDT", 0.001, 1.0, 1.0, 5.0, True)}   # testnet 2026-12-12: step 1 UNI
    orders, skipped = plan_orders({"UNIUSDT": -6.0}, {}, {"UNIUSDT": 3.8083}, rules, max_open=30.0)
    assert orders == [Order("UNIUSDT", "SELL", 2.0, False)] and skipped == {}  # 1 UNI = 3.81 < 5: 2 UNI
    orders, skipped = plan_orders({"UNIUSDT": -6.0}, {}, {"UNIUSDT": 3.8083}, rules, max_open=7.0)
    assert orders == [] and "above 7.0" in skipped["UNIUSDT"]


def test_round_step_up():
    assert round_step(1.2301, 0.01, up=True) == 1.24
    assert round_step(1.31, 1.0, up=True) == 2.0


def test_needed_leverage():
    assert needed_leverage(60, 10, 0.5, 20) == 12
    assert needed_leverage(3, 10, 0.5, 20) == 1
    assert needed_leverage(1000, 10, 0.5, 20) == 20


class FakePublic:
    def rules(self):
        return {c: SymbolRules(c, 0.0001, 0.1, 0.1, 5.0, True) for c in COINS}

    def mark_prices(self):
        return {c: 1.0 for c in COINS}


def _signal(t, top=22, bottom=0):
    m = pd.Series(0.0, index=COINS)
    m.iloc[top], m.iloc[bottom] = 0.3, -0.3
    latest = pd.DataFrame({"margin": m, "difficulty": 0.0})
    rows = pd.DataFrame({"difficulty": [0.0] * 23})
    return lambda: {"time": t, "latest": latest, "rows": rows}


def test_paper_cycle_opens_one_long_one_short_and_skips_a_repeated_bar():
    cfg = BotConfig(base_notional=6.0)
    state: dict = {"cohorts": []}
    venue = PaperVenue(FakePublic(), state.setdefault("paper", {}), 10.0)
    t0 = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    rec = run_cycle(cfg, _signal(t0), venue, state, log=lambda *_: None)
    assert venue.positions() == {COINS[22]: pytest.approx(6.0), COINS[0]: pytest.approx(-6.0)}
    assert rec["leverage"] == 3 and len(state["cohorts"]) == 2
    assert run_cycle(cfg, _signal(t0), venue, state, log=lambda *_: None)["skipped"] == "bar already traded"
    for k in range(1, 6):                                        # 5 more bars, other coins: the first cohort expires
        run_cycle(cfg, _signal(t0 + k * pd.Timedelta("4h"), top=21, bottom=1), venue, state, log=lambda *_: None)
    pos = venue.positions()
    assert COINS[22] not in pos and COINS[0] not in pos
    assert pos[COINS[21]] == pytest.approx(30.0) and pos[COINS[1]] == pytest.approx(-30.0)
    assert venue.equity() == pytest.approx(10.0 - 0.0002 * (12 + 12 + 60), abs=1e-9)


def test_kill_switch_closes_everything_and_halts():
    cfg = BotConfig(kill_frac=0.5)
    state = {"cohorts": [], "start_equity": 30.0}
    venue = PaperVenue(FakePublic(), state.setdefault("paper", {}), 10.0)
    state["paper"]["pos"] = {COINS[3]: {"qty": 5.0, "entry": 1.0}}
    rec = run_cycle(cfg, _signal(pd.Timestamp("2026-01-01", tz="UTC")), venue, state, log=lambda *_: None)
    assert rec["kill"] and venue.positions() == {} and state["halted"]
    assert run_cycle(cfg, _signal(pd.Timestamp("2026-01-02", tz="UTC")), venue, state,
                     log=lambda *_: None) == {"skipped": "halted"}


def test_decide_drops_a_coin_whose_minimum_is_above_the_leg_cap():
    rules = {c: SymbolRules(c, 0.01, 0.001, 0.001, 100.0 if c == COINS[22] else 5.0, True) for c in COINS}
    sig = _signal(pd.Timestamp("2026-01-01", tz="UTC"))()
    d = decide(BotConfig(), sig["latest"], sig["rows"], sig["time"], [], rules, 10.0)
    assert list(d["targets"]) == [COINS[0]] and "above max_leg" in d["notes"][0]


class FakeApi:
    """A Binance stand-in for LiveVenue: the first post-only order expires (would trade), the second fills."""

    def __init__(self):
        self.calls = []

    def book(self, symbol):
        return 1.0, 1.001

    def limit_post_only(self, symbol, side, qty, price, reduce_only=False, client_id=None):
        self.calls.append(("limit", side, qty, price, reduce_only))
        n = sum(c[0] == "limit" for c in self.calls)
        return {"orderId": n, "status": "EXPIRED" if n == 1 else "NEW"}

    def order(self, symbol, order_id):
        return {"status": "FILLED", "executedQty": "6.0", "avgPrice": "1.0"}

    def cancel(self, symbol, order_id):
        return None

    def market(self, symbol, side, qty, reduce_only=False, client_id=None):
        raise BinanceError(400, -1, "should not be called")


def test_live_venue_requotes_an_expired_post_only_and_fills_as_maker():
    api = FakeApi()
    v = LiveVenue(api, wait_s=0, deadline_s=10, sleep=lambda *_: None)
    rules = {"AUSDT": SymbolRules("AUSDT", 0.001, 0.1, 0.1, 5.0, True)}
    f = v.execute([Order("AUSDT", "BUY", 6.0, False)], rules)[0]
    assert f.qty == 6.0 and f.maker_qty == 6.0 and f.price == 1.0 and len(api.calls) == 2


def test_live_venue_clamps_leverage_to_the_symbol_maximum_in_cross_margin():
    api = FakeApi()
    api.max_leverage = lambda symbol: 50
    api.set_margin_type = lambda symbol, kind: api.calls.append(("margin", kind))
    api.set_leverage = lambda symbol, lev: api.calls.append(("lev", lev))
    v = LiveVenue(api, wait_s=0, deadline_s=10, sleep=lambda *_: None)
    v.set_leverage("AUSDT", 125)
    v.set_leverage("AUSDT", 7)
    assert api.calls == [("margin", "CROSSED"), ("lev", 50), ("margin", "CROSSED"), ("lev", 7)]


class FakeSession:
    def __init__(self, status, body):
        self.status, self.body, self.urls = status, body, []

    def request(self, method, url, headers=None, timeout=None):
        self.urls.append((method, url, headers))
        s, b = self.status, self.body

        class R:
            status_code = s

            def json(self):
                return b
        return R()


def test_client_signs_and_never_puts_the_secret_in_the_url():
    sess = FakeSession(200, {"totalMarginBalance": "10.5"})
    api = Binance("https://x", key="K", secret="SECRET", session=sess)
    assert api.equity() == 10.5
    method, url, headers = sess.urls[0]
    assert "signature=" in url and "SECRET" not in url and headers == {"X-MBX-APIKEY": "K"}


def test_client_raises_binance_errors_with_their_code():
    sess = FakeSession(400, {"code": -2019, "msg": "Margin is insufficient."})
    api = Binance("https://x", key="K", secret="S", session=sess)
    with pytest.raises(BinanceError) as e:
        api.market("AUSDT", "BUY", 1.0)
    assert e.value.code == -2019


def test_complete_bars_drops_a_4h_bar_that_has_not_closed():
    from nig_timenet_torch.trade.signals import complete_bars
    idx = pd.date_range("2026-12-12 00:00", "2026-12-12 10:00", freq="1h", tz="UTC")      # newest closed: 10:00-11:00
    f = pd.DataFrame({"close": range(len(idx))}, index=idx)
    assert complete_bars(f, "1h", "4h").index.max() == pd.Timestamp("2026-12-12 07:00", tz="UTC")
    g = pd.DataFrame({"close": range(12)}, index=pd.date_range("2026-12-12 00:00", periods=12, freq="1h", tz="UTC"))
    assert len(complete_bars(g, "1h", "4h")) == 12                                     # 11:00-12:00 closed: all kept
