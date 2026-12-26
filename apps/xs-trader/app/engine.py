"""The frozen models in NumPy alone: MASTER (four seeds), the risk model of the shorts, and the rule of the book.

It repeats ``lab/xs`` of the research project (xs_data, xs_master, xs_paper, xs_book, xs_short) without pandas, PyTorch or
LightGBM; ``tests/test_same_as_research.py`` compares the two. Input ``m``: days x coins arrays ``o h l c qv vwap fund``; row
``d`` holds the candles closed by 00:00 UTC of ``days[d]``. Nothing here is trained or tuned."""
import json
import warnings
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parents[1] / "model"
SEEDS, BACK, HOLD, SHARE, CAP, DROP, TARGET = (2, 3, 4, 5), 8, 5, 0.10, 0.05, 0.20, 3.0
MIN_AGE, MIN_QV, AGE, SHOCK = 90, 3e6, 200, 0.20
NEED, WINDOW = 205, 225                                            # days of candles the features look back; what a day is judged on
READ = 60 + BACK                                                   # the days whose universe is read


# ---------------------------------------------------------------- helpers (pandas' rules: NaN is skipped, few values: NaN)
@contextmanager
def silent():
    """Empty windows of coins that are not in the universe are no news."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def lag(a: np.ndarray, n: int = 1) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    out[n:] = a[:-n]
    return out


def rolling(a: np.ndarray, n: int, least: int, what, tail: int) -> np.ndarray:
    """``what(window)`` over the last ``n`` rows where at least ``least`` values are there, for the last ``tail`` rows."""
    out = np.full(a.shape, np.nan)
    for d in range(max(0, len(a) - tail), len(a)):
        w = a[max(0, d - n + 1):d + 1]
        ok = np.isfinite(w).sum(0) >= least
        if ok.any():
            out[d][ok] = what(w[:, ok])
    return out


def mean(w):
    return np.nanmean(w, axis=0)


def std(w):
    return np.nanstd(w, axis=0, ddof=1)


def pct_rank(v: np.ndarray) -> np.ndarray:
    """Percentile rank with ties averaged; NaN stays NaN."""
    out, ok = np.full(len(v), np.nan), np.isfinite(v)
    _, inv, cnt = np.unique(v[ok], return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    out[ok] = (top - (cnt - 1) / 2)[inv] / ok.sum()
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# ---------------------------------------------------------------- what the models see
def universe(m: dict, weekday: np.ndarray) -> np.ndarray:
    """90 days old, 30-day median turnover of 3 M$ a day, and alive on weekends; the last ``READ`` days. ``weekday``: Monday is 0."""
    c = m["c"]
    r = np.abs(np.log(c) - np.log(lag(c)))
    we = np.isin(weekday, (6, 0))[:, None]                         # the bars of Saturday and Sunday
    end, week = (rolling(np.where(k, r, np.nan), 90, n, mean, READ) for k, n in ((we, 16), (~we, 40)))
    liquid = rolling(m["qv"], 30, 25, lambda w: np.nanmedian(w, axis=0), READ) >= MIN_QV
    with np.errstate(invalid="ignore"):
        return (np.isfinite(c).cumsum(0) >= MIN_AGE) & liquid & (end / week > 0.45) & np.isfinite(c)


def alpha158(m: dict, d: int) -> dict[str, np.ndarray]:
    """Qlib's Alpha158 formulas (MIT licence) on row ``d``; volume is the dollar volume."""
    o, h, lo, c, v, w = (m[k][d] for k in ("o", "h", "l", "c", "qv", "vwap"))
    e, hi_oc, lo_oc = 1e-12, np.maximum(o, c), np.minimum(o, c)
    f = {"KMID": (c - o) / o, "KLEN": (h - lo) / o, "KMID2": (c - o) / (h - lo + e), "KUP": (h - hi_oc) / o,
         "KUP2": (h - hi_oc) / (h - lo + e), "KLOW": (lo_oc - lo) / o, "KLOW2": (lo_oc - lo) / (h - lo + e),
         "KSFT": (2 * c - h - lo) / o, "KSFT2": (2 * c - h - lo) / (h - lo + e),
         "OPEN0": o / c, "HIGH0": h / c, "LOW0": lo / c, "VWAP0": w / c}
    C, V, H, L = (m[k][d - 60:d + 1] for k in ("c", "qv", "h", "l"))   # 61 rows: one more for the changes
    dc, dv, ret, vret = np.diff(C, axis=0), np.diff(V, axis=0), C[1:] / C[:-1], V[1:] / V[:-1]
    lv, lvr, wabs = np.log(V[1:] + 1), np.log(vret + 1), np.abs(ret - 1) * V[1:]

    def corr(a, b):
        a, b = a - a.mean(0), b - b.mean(0)
        return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))

    for n in (5, 10, 20, 30, 60):
        r, x, s = C[-n:], np.arange(n)[:, None] - (n - 1) / 2, str(n)
        sxx = (x ** 2).sum()
        beta, avg, var = (r * x).sum(0) / sxx, r.mean(0), r.var(0) * n
        top, bot = H[-n:].max(0), L[-n:].min(0)
        bad = ~np.isfinite(r).all(0)
        up, dn = np.quantile(np.where(bad, 0, r), (0.8, 0.2), axis=0)
        up, dn = np.where(bad, np.nan, up), np.where(bad, np.nan, dn)
        below, same = (r < c).sum(0), (r == c).sum(0)
        f |= {"ROC" + s: C[-n - 1] / c, "MA" + s: avg / c, "STD" + s: r.std(0, ddof=1) / c, "BETA" + s: beta / c,
              "RSQR" + s: beta ** 2 * sxx / (var + e), "RESI" + s: (c - avg - beta * (n - 1) / 2) / c, "MAX" + s: top / c,
              "MIN" + s: bot / c, "QTLU" + s: up / c, "QTLD" + s: dn / c,
              "RANK" + s: np.where(bad, np.nan, (below + (same + 1) / 2) / n), "RSV" + s: (c - bot) / (top - bot + e)}
        imax = np.where(np.isfinite(top), H[-n:].argmax(0) / n, np.nan)
        imin = np.where(np.isfinite(bot), L[-n:].argmin(0) / n, np.nan)
        f |= {"IMAX" + s: imax, "IMIN" + s: imin, "IMXD" + s: imax - imin, "CORR" + s: corr(r, lv[-n:]),
              "CORD" + s: corr(ret[-n:], lvr[-n:]), "CNTP" + s: (dc[-n:] > 0).mean(0), "CNTN" + s: (dc[-n:] < 0).mean(0)}
        f["CNTD" + s] = f["CNTP" + s] - f["CNTN" + s]
        p, q = dc[-n:], dv[-n:]
        tot, vtot = np.abs(p).sum(0) + e, np.abs(q).sum(0) + e
        f |= {"SUMP" + s: p.clip(min=0).sum(0) / tot, "SUMN" + s: (-p).clip(min=0).sum(0) / tot,
              "VMA" + s: V[-n:].mean(0) / (v + e), "VSTD" + s: V[-n:].std(0, ddof=1) / (v + e),
              "WVMA" + s: wabs[-n:].std(0, ddof=1) / (wabs[-n:].mean(0) + e),
              "VSUMP" + s: q.clip(min=0).sum(0) / vtot, "VSUMN" + s: (-q).clip(min=0).sum(0) / vtot}
        f["SUMD" + s] = f["SUMP" + s] - f["SUMN" + s]
        f["VSUMD" + s] = f["VSUMP" + s] - f["VSUMN" + s]
    return f


def market(m: dict, uni: np.ndarray, coins: list[str]) -> np.ndarray:
    """MASTER's 63 gate inputs: Bitcoin, Ether and the basket of ``uni``: return and turnover, now and over 5 to 60 days; the
    last ``BACK`` days."""
    c = m["c"].copy()
    for d in range(1, len(c)):                                     # pandas fills a gap before it takes the change
        c[d] = np.where(np.isfinite(c[d]), c[d], c[d - 1])
    r, cols = c / lag(c) - 1, []
    b, e = coins.index("BTCUSDT"), coins.index("ETHUSDT")
    for ret, amt in ((r[:, b], m["qv"][:, b]), (r[:, e], m["qv"][:, e]),
                     (np.nanmean(np.where(uni, r, np.nan), axis=1), np.nansum(np.where(uni, m["qv"], np.nan), axis=1))):
        cols.append(ret)
        ret, amt = ret[:, None], amt[:, None]
        for n in (5, 10, 20, 30, 60):
            cols += [rolling(ret, n, n, mean, BACK)[:, 0], rolling(ret, n, n, std, BACK)[:, 0],
                     (rolling(amt, n, n, mean, BACK) / amt)[:, 0], (rolling(amt, n, n, std, BACK) / amt)[:, 0]]
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------- MASTER (MIT licence, model/LICENSE-MASTER)
def master(x: np.ndarray, w: dict) -> np.ndarray:
    """``x``: coins x 8 days x 221 inputs -> one score a coin."""
    def lin(v, name):
        out = (v.reshape(-1, v.shape[-1]) @ w[name + ".weight"].T).reshape(*v.shape[:-1], -1)   # one product, not one a coin
        return out + w[name + ".bias"] if name + ".bias" in w else out

    def norm(v, name):
        a = v - v.mean(-1, keepdims=True)
        return a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-5) * w[name + ".weight"] + w[name + ".bias"]

    def attention(v, name, heads, cool):
        v = norm(v, name + ".norm1")
        q, k, u = (np.split(lin(v, f"{name}.{p}trans"), heads, axis=-1) for p in "qkv")
        a = np.concatenate([softmax(i @ j.swapaxes(1, 2) / cool) @ z for i, j, z in zip(q, k, u, strict=True)], axis=-1)
        a = norm(v + a, name + ".norm2")
        return a + lin(np.maximum(lin(a, name + ".ffn.0"), 0), name + ".ffn.3")

    gate = 158 * softmax(lin(x[:, -1, 158:], "feature_gate.trans") / 5)
    v = lin(x[:, :, :158] * gate[:, None], "layers.0") + w["layers.1.pe"][:x.shape[1]]
    v = attention(v, "layers.2", 4, 1.0)
    v = attention(v.swapaxes(0, 1), "layers.3", 2, np.float32(128 ** 0.5)).swapaxes(0, 1)
    h = lin(v, "layers.4.trans")
    a = softmax((h @ h[:, -1, :, None])[..., 0])
    return lin((a[:, None] @ v)[:, 0], "layers.5")[:, 0]


# ---------------------------------------------------------------- the risk of a jump against a short
def risk_inputs(m: dict, uni: np.ndarray, free: np.ndarray, d: int) -> dict[str, np.ndarray]:
    lc, c = np.log(m["c"]), m["c"]
    r, open_ = c / lag(c) - 1, uni & free
    basket = np.array([v[k].mean() if (k := o & np.isfinite(v)).any() else np.nan for v, o in zip(r, open_, strict=True)])
    over = np.abs(r - basket[:, None])
    fund = m["fund"][d - 8:d - 1].mean(0)                          # seven days that ended before the decision
    qv = np.nanmedian(m["qv"][d - 29:d + 1], axis=0)
    dl, move = np.diff(lc[d - 60:d + 1], axis=0), over[d - 29:d + 1]
    enough = np.isfinite(dl).sum(0) >= 40
    jumps = [(over[i] > SHOCK)[open_[i]].mean() for i in range(d - 6, d + 1)]
    n = c.shape[1]
    return {"age": np.minimum(np.isfinite(c[:d + 1]).sum(0), AGE), "turnover": qv,
            "vol60": np.where(enough, np.nanstd(dl, axis=0, ddof=1), np.nan), "ret5": lc[d] - lc[d - 5],
            "ret30": lc[d] - lc[d - 30], "funding": fund, "vol_spike": m["qv"][d] / qv,
            "maxmove30": np.where(np.isfinite(move).sum(0) >= 25, np.nanmax(move, axis=0), np.nan),
            "basket30": np.full(n, basket[d - 29:d + 1].sum()), "basketvol20": np.full(n, basket[d - 19:d + 1].std(ddof=1)),
            "dispersion": np.full(n, np.nanstd((lc[d] - lc[d - 5])[open_[d]], ddof=1)), "shocks7": np.full(n, np.mean(jumps)),
            "funding_mean": np.full(n, fund[open_[d]].mean())}


def read_trees(path: Path) -> tuple[list[str], list[dict]]:
    names, trees = [], []
    for ln in path.read_text().splitlines():
        k, _, v = ln.partition("=")
        if k == "feature_names":
            names = v.split()
        elif k == "Tree":
            trees.append({})
        elif trees and k in ("split_feature", "decision_type", "left_child", "right_child"):
            trees[-1][k] = np.array(v.split(), int)
        elif trees and k in ("threshold", "leaf_value"):
            trees[-1][k] = np.array(v.split(), float)
        elif ln == "end of trees":
            break
    return names, trees


def jump_risk(x: np.ndarray, trees: list[dict]) -> np.ndarray:
    """LightGBM's binary prediction. ``x``: rows x inputs."""
    x, total = x.astype(np.float32).astype(float), np.zeros(len(x))
    for t in trees:
        node = np.zeros(len(x), int)
        while (go := node >= 0).any():
            i = node[go]
            v, kind = x[go, t["split_feature"][i]], t["decision_type"][i]
            nan = np.isnan(v)
            left = np.where(nan & (kind >> 2 & 3 == 2), kind & 2 > 0, np.where(nan, 0.0, v) <= t["threshold"][i])
            node[go] = np.where(left, t["left_child"][i], t["right_child"][i])
        total += t["leaf_value"][-node - 1]
    return 1 / (1 + np.exp(-total))


# ---------------------------------------------------------------- one decision
class Day:
    """What every daily model may read for the decision at 00:00 UTC of ``days[d]`` (datetime64[D]): ``rows`` (each coin's 4 h candles;
    only those before ``end`` are known), the daily matrices ``m`` up to row ``d``, the judged coins ``u``. Shared
    parts are made once; ``shared``: a dict for several days in a row, whose features overlap."""

    def __init__(self, m: dict, days: np.ndarray, coins: list[str], d: int = -1, rows: dict | None = None,
                 shared: dict | None = None):
        d = d % len(days)
        if d < NEED - 1:
            raise ValueError(f"{d + 1} days of candles, {NEED} are needed")
        a = max(0, d + 1 - WINDOW)                                 # the same days, however many there are: the same answer
        self.m = {k: v[a:d + 1] for k, v in m.items()}
        self.days, self.coins, self.rows = days[a:d + 1].astype("datetime64[D]"), coins, rows or {}
        self.d, self.end = len(self.days) - 1, int(days[d].astype("datetime64[ms]").astype(np.int64))
        self.sealed = set(json.loads((MODEL / "sealed.json").read_text()))
        self.free, self.kept = np.array([c not in self.sealed for c in coins]), {}
        self.shared = {} if shared is None else shared
        with silent():
            self.uni = universe(self.m, (self.days.astype(int) + 3) % 7)
        self.u = np.flatnonzero(self.uni[self.d])
        if len(self.u) < 20:
            raise ValueError(f"only {len(self.u)} coins can be judged: the candles are not complete")

    def features(self, back: int, names: list[str]) -> np.ndarray:
        """Alpha158 of the judged coins ``back`` days before the decision, not scaled: coins x 158."""
        if back not in self.kept:
            when = self.days[self.d - back]
            if when not in self.shared:
                f = alpha158(self.m, self.d - back)
                if list(f) != names:
                    raise ValueError("the features are not the ones the model was trained on")
                self.shared[when] = np.stack(list(f.values()), 1).astype(np.float32)
                for old in [k for k in self.shared if k < self.days[self.d - BACK]]:
                    del self.shared[old]
            x = self.shared[when][self.u]
            self.kept[back] = np.where(np.isfinite(x), x, np.nan)
        return self.kept[back]

    @cached_property
    def spread(self) -> tuple[np.ndarray, np.ndarray]:
        """Every coin's volatility a day and its beta to the basket, over 60 days."""
        lc, d = np.log(self.m["c"]), self.d
        r = (lc - lag(lc))[d - 59:d + 1]
        b = np.nanmean(np.where(self.uni[d - 59:d + 1], r, np.nan), axis=1)
        ok, n = np.isfinite(r), np.isfinite(r).sum(0)
        x, y = np.where(ok, r, 0.0), np.where(ok, b[:, None], 0.0)
        vol = np.where(n >= 40, np.sqrt((np.where(ok, r - x.sum(0) / n, 0.0) ** 2).sum(0) / (n - 1)), np.nan)
        beta = np.where(n >= 40, ((x * y).sum(0) / n - x.sum(0) / n * y.sum(0) / n) * n / (n - 1), np.nan) / b.var(ddof=1)
        return vol, beta

    def facts(self, net: dict) -> dict[str, np.ndarray]:
        """What the sizes need of every coin, whichever model picks it. ``net``: ``load_risk()``."""
        inputs = risk_inputs(self.m, self.uni, self.free, self.d)
        if list(inputs) != net["risk_names"]:
            raise ValueError("the inputs are not the ones the risk model was trained on")
        risk = np.full(len(self.coins), np.nan)
        risk[self.u] = jump_risk(np.stack([v[self.u] for v in inputs.values()], 1), net["trees"])
        vol, beta = self.spread
        return {"risk": risk, "vol": vol, "beta": beta, "atr": atr(self.m, self.d), "close": self.m["c"][self.d]}


def master_said(day: Day, net: dict) -> list[np.ndarray]:
    """What each seed of a MASTER net says of the coins ``day.u``."""
    mk = market({k: v[:, day.free] for k, v in day.m.items()}, day.uni[:, day.free],
                [c for c, k in zip(day.coins, day.free, strict=True) if k])
    x = np.stack([np.concatenate([day.features(b, net["names"]), np.repeat(mk[day.d - b][None], len(day.u), 0)], 1)
                  for b in range(BACK - 1, -1, -1)], 1).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    x = np.nan_to_num(np.clip((x - net["med"]) / net["mad"], -3, 3)).astype(np.float32)
    return [master(x, w) for w in net["nets"]]


def master_scores(day: Day, net: dict) -> np.ndarray:
    """MASTER's score of every coin: the mean of its seeds' percentile ranks."""
    ranks = [pct_rank(y) for y in master_said(day, net)]
    out = np.full(len(day.coins), np.nan)
    out[day.u] = sum(ranks[1:], ranks[0]) / len(ranks)
    return out


def master_lean(day: Day, net: dict) -> tuple[np.ndarray, np.ndarray]:
    """The MASTER that leans (``lab`` arm ``masterabs``), by coin: the mean of its seeds' percentile ranks, and the share of the
    seeds whose forecast is above their centre, which calls the coin up."""
    said = master_said(day, net)
    out, up = (np.full(len(day.coins), np.nan) for _ in range(2))
    out[day.u] = np.mean([pct_rank(y) for y in said], axis=0)
    up[day.u] = np.mean([y > c for y, c in zip(said, net["centre"], strict=True)], axis=0)
    return out, up


def load_side(folder: Path = MODEL) -> dict:
    """``master_side.npz``: two seeds, kept in half precision as the research scored them."""
    z = np.load(folder / "master_side.npz")
    return {"names": [str(n) for n in z["names"]], "med": z["med"], "mad": z["mad"], "centre": z["centre"],
            "nets": [{n.split("/", 1)[1]: z[n].astype(np.float32) for n in z.files if n.startswith(f"s{k}/")} for k in (2, 3)]}


# ---------------------------------------------------------------- the day's trades
def book(order: np.ndarray, k: int, vol: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """A beta-neutral book: the last ``k`` of ``order`` (weakest first) are bought and the first ``k`` sold, by 1 / volatility."""
    out, legs, cap = np.zeros(len(vol)), [], max(CAP, 0.5 / k)     # fewer than ten a side: the cap lets half the capital in
    for j in (order[-k:], order[:k]):
        w = 1 / vol[j]
        w = np.minimum(w / w.sum() * 0.5, cap)
        legs.append((j, w, max(float((w * beta[j]).sum()), 0.05)))
    low = min(legs[0][2], legs[1][2])
    for sign, (j, w, bt) in zip((1, -1), legs, strict=True):
        out[j] = sign * w * low / bt
    return out


def drop_riskiest(w: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shorts without the riskiest fifth (of five or more), scaled back to the leg's gross; and which ones were dropped."""
    s = np.flatnonzero(w < 0)
    out = np.zeros(len(w), bool)
    if len(s) < 5:
        return w, out
    order = s[np.argsort(np.nan_to_num(risk[s], nan=-1.0), kind="stable")]
    out[order[np.arange(1, len(s) + 1) / len(s) > 1 - DROP]] = True
    kept = np.where((w < 0) & ~out, w, 0.0)
    return np.where(w > 0, w, kept * (w[s].sum() / kept.sum())), out


def atr(m: dict, d: int) -> np.ndarray:
    h, lo, p = m["h"][d - 13:d + 1], m["l"][d - 13:d + 1], m["c"][d - 14:d]
    tr = np.fmax(np.fmax(h - lo, np.abs(h - p)), np.abs(lo - p))
    return np.where(np.isfinite(tr).sum(0) >= 10, np.nanmean(tr, axis=0), np.nan)


def load_risk(folder: Path = MODEL) -> dict:
    names, trees = read_trees(folder / "up_shock.txt")
    return {"risk_names": names, "trees": trees}


def load_model(folder: Path = MODEL) -> dict:
    z = np.load(folder / "weights.npz")
    return {"names": [str(n) for n in z["names"]], "med": z["med"], "mad": z["mad"],
            "nets": [{n.split("/", 1)[1]: z[n] for n in z.files if n.startswith(f"s{k}/")} for k in SEEDS]}
