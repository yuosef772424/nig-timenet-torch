"""Round ENTRYFILTER (../PREREGISTERED.md): ``python entry_filters.py ROOT SCORES.npz CACHE`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "2026-12-24-take-profit" / "readers"))
import take_profit as T  # noqa: E402
import xs_short as Z  # noqa: E402

W, B, X = T.W, T.B, T.X
P = 0.05 / 8


def supertrend(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 10, k: float = 3.0) -> np.ndarray:
    """+1 / -1 per row and coin (0 before there are ``n`` candles), Wilder's ATR; a missing candle keeps the state."""
    size = c.shape[1]
    d, atr, up, dn = np.zeros(c.shape), np.full(size, np.nan), np.full(size, np.nan), np.full(size, np.nan)
    now, seen, total, prev = np.zeros(size), np.zeros(size), np.zeros(size), np.full(size, np.nan)
    for t in range(len(c)):
        ok = np.isfinite(c[t])
        tr = np.fmax(h[t] - lo[t], np.fmax(np.abs(h[t] - prev), np.abs(lo[t] - prev)))
        seen, total = seen + ok, np.where(ok & (seen < n), total + np.where(ok, tr, 0), total)
        atr = np.where(ok, np.where(seen < n, np.nan, np.where(seen == n, total / n, (atr * (n - 1) + tr) / n)), atr)
        go = ok & np.isfinite(atr)
        mid = (h[t] + lo[t]) / 2
        a, b = mid - k * atr, mid + k * atr
        a, b = np.where(prev > up, np.fmax(a, up), a), np.where(prev < dn, np.fmin(b, dn), b)
        new = np.where(now == 0, 1, np.where(c[t] > dn, 1, np.where(c[t] < up, -1, now)))
        now, up, dn = np.where(go, new, now), np.where(go, a, up), np.where(go, b, dn)
        prev = np.where(ok, c[t], prev)
        d[t] = now
    return d


def worst_fifth(leg: np.ndarray, value: np.ndarray) -> np.ndarray:
    v = pd.DataFrame(np.where(leg, np.nan_to_num(value, nan=-np.inf), np.nan))
    return v.rank(axis=1, pct=True, method="first").to_numpy() > 0.8


def signals(m: dict, c4: dict) -> dict:
    """What the filters look at; row d is known at 00:00 of day d."""
    r = m["c"].diff()
    gain, loss = (x.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean() for x in (r, -r))
    four = supertrend(c4["h"], c4["l"], c4["c"])                   # row 6 d - 2 is the 20:00 candle, closed at 00:00 of d
    daily = supertrend(*(m[k].to_numpy() for k in "hlc"))
    rows = 6 * np.arange(len(daily)) - 2
    return {"day": daily, "4h": np.where(rows[:, None] >= 0, four[np.maximum(rows, 0)], 0),
            "btc": daily[:, [m["c"].columns.get_loc("BTCUSDT")]], "rsi": (100 * gain / (gain + loss)).to_numpy(),
            "fund": m["fund"].shift(2).rolling(3).sum().to_numpy(), "turn": m["qv"].rolling(30, min_periods=25).median().to_numpy()}


def keep(w: np.ndarray, s: dict, spread=None, other=None) -> dict[str, np.ndarray]:
    q = np.sign(w)
    fifth = lambda v: ~(worst_fifth(q > 0, v) | worst_fifth(q < 0, v))  # noqa: E731
    out = {"TREND": s["day"] == q, "TREND4H": s["4h"] == q, "MARKET": np.broadcast_to(s["btc"], w.shape) == q,
           "STRETCH": ~(((q > 0) & (s["rsi"] > 70)) | ((q < 0) & (s["rsi"] < 30))),
           "FUNDING": ~(worst_fifth(q > 0, s["fund"]) | worst_fifth(q < 0, -s["fund"])), "LIQUID": fifth(-s["turn"])}
    if other is not None:
        out |= {"SEEDS": fifth(spread), "SECOND": np.where(q > 0, other > 0.5, other <= 0.5)}
    return {k: v & (q != 0) for k, v in out.items()}


def rebuild(w: np.ndarray, k: np.ndarray, neutral: bool = True) -> np.ndarray:
    if not neutral:
        return np.where(k, w, 0.0)
    legs = [np.where(w > 0, w, 0.0), np.where(w < 0, w, 0.0)]
    with np.errstate(invalid="ignore", divide="ignore"):
        share = [np.nan_to_num((g * k).sum(1, keepdims=True) / g.sum(1, keepdims=True)) for g in legs]
        size = np.minimum(1, 3 * np.minimum(*share))
        return sum(np.nan_to_num(g * k / s) * size for g, s in zip(legs, share, strict=True))


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    sig, spread = W.load_scores(sys.argv[2], uni)
    risk = pd.read_pickle(sys.argv[3])["risk"]["up"]
    c4 = T.candles(sys.argv[1], uni.index, uni.columns)
    s = signals(m, c4)
    cut = 1700                                                      # the filters of day ``cut`` from data that ends there
    a = signals({k: v.iloc[:cut + 1] for k, v in m.items()}, {k: v[:6 * cut - 1] for k, v in c4.items()} | {
        k: np.concatenate([v[:6 * cut - 1], np.full((6, v.shape[1]), np.nan)]) for k, v in c4.items()})
    print("CHECK no future:", {k: bool(np.array_equal(a[k][cut], s[k][cut], equal_nan=True)) for k in s},
          "day", uni.index[cut].date())
    px, f = m["px"].to_numpy(), m["fund"].to_numpy()
    four = (uni.index >= W.SPANS["four years"].start) & (uni.index <= X.HOLDOUT - pd.Timedelta(days=X.HOLD + 1))
    late = (uni.index >= W.SPANS["2024-26"].start)[four]

    def trades(raw: np.ndarray) -> tuple:
        d, j = np.nonzero((raw != 0) * four[:, None] * np.isfinite(px))
        q, e, end = np.sign(raw[d, j]), px[d, j], px[d + X.HOLD, j]
        seen = pd.DataFrame(c4["c"][6 * d[:, None] + np.arange(T.BARS), j[:, None]]).ffill(axis=1).to_numpy()[:, -1]
        end = np.where(np.isfinite(end), end, np.where(np.isfinite(seen), seen, e))
        fund = np.cumsum(np.stack([f[d + i, j] for i in range(X.HOLD)], 1), 1)
        return d, j, q, T.net_of(q, e, end, np.full(len(d), T.BARS), fund)

    def book(v: np.ndarray, t: tuple) -> np.ndarray:
        d, j, _, n = t
        return 100 * np.bincount(d, np.abs(v[d, j]) / X.HOLD * n, len(four))[four]

    def fall(x: np.ndarray) -> float:
        eq = (1 + x / 100).cumprod()
        return 100 * (1 - eq / np.maximum.accumulate(eq)).max()

    def sharpe(x: np.ndarray) -> str:                               # added after the reading: some filters use less capital
        return f"Sharpe {x.mean() / x.std() * 365 ** 0.5:.2f} ({', '.join(f'{x[h].mean() / x[h].std() * 365 ** 0.5:.2f}' for h in (~late, late))})"

    rng, twin = np.random.default_rng(0), {}
    for _ in range(10):
        r = pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni)
        w = B.weights(r, m, uni, hold=1).to_numpy()
        t = trades(w)
        base = book(w, t)
        for k, v in keep(w, s).items():
            twin[k] = twin.get(k, 0) + (book(rebuild(w, v, k != "MARKET"), t) - base) / 10

    raw = B.weights(sig["MASTER"], m, uni, hold=1)
    w = raw.to_numpy()
    t = trades(w)
    d, j, q, n = t
    base = book(w, t)
    z = Z.filtered(raw, risk)[0].to_numpy()
    zb = book(z, t)
    p = lambda x: f"{100 * x.mean():+.3f}" if len(x) else "  -  "  # noqa: E731
    print(f"\nMASTER plain: trades {len(d)} hit {100 * (n > 0).mean():.1f} % a trade {p(n)} long {p(n[q > 0])} short {p(n[q < 0])}"
          f" book {base.mean():+.4f} max fall {fall(base):.1f} % {sharpe(base)};"
          f" with the SHORTS filter {zb.mean():+.4f} max fall {fall(zb):.1f} % {sharpe(zb)}\n")
    ks = keep(w, s, spread["MASTER"].to_numpy(), sig["OWNMSE"].to_numpy())
    kz = keep(z, s, spread["MASTER"].to_numpy(), sig["OWNMSE"].to_numpy())
    for k in ("TREND", "TREND4H", "MARKET", "STRETCH", "FUNDING", "SEEDS", "SECOND", "LIQUID"):
        new = rebuild(w, ks[k], k != "MARKET")
        g, x = ks[k][d, j], book(new, t)
        gross = np.abs(new[four]).sum(1).mean() / np.abs(w[four]).sum(1).mean()
        dif = x - base
        lo, hi = T.ci(dif, P)
        by = dif[~late].mean(), dif[late].mean()
        v = "HELPS" if lo > 0 and min(by) > 0 else "HURTS" if hi < 0 else "no difference shown"
        o = np.sort(n[g])[:g.sum() // 100]
        print(f"{k:8s} trades {g.sum():6d} hit {100 * (n[g] > 0).mean():.1f} %  a trade {p(n[g])} (long {p(n[g & (q > 0)])} short "
              f"{p(n[g & (q < 0)])}), left out {p(n[~g])} (long {p(n[~g & (q > 0)])} short {p(n[~g & (q < 0)])})  worst 1 % {100 * o.mean():+.0f}"
              f"\n         book {x.mean():+.4f} gross {gross:.2f} max fall {fall(x):.1f} % {sharpe(x)}  less plain {dif.mean():+.4f} "
              f"CI99.4 [{lo:+.4f}, {hi:+.4f}] halves {by[0]:+.3f} {by[1]:+.3f} -> {v}")
        if k in twin:
            a, b = T.ci(twin[k], 0.05)
            a2, b2 = T.ci(dif - twin[k], 0.05)
            print(f"         RANDOM x 10: {twin[k].mean():+.4f} [{a:+.4f}, {b:+.4f}]; MASTER's less RANDOM's "
                  f"{(dif - twin[k]).mean():+.4f} [{a2:+.4f}, {b2:+.4f}]")
        y = book(rebuild(z, kz[k], k != "MARKET"), t)
        a, b = T.ci(y - zb, 0.05)
        print(f"         on top of SHORTS: book {y.mean():+.4f} max fall {fall(y):.1f} % {sharpe(y)}, less SHORTS {(y - zb).mean():+.4f} "
              f"CI95 [{a:+.4f}, {b:+.4f}]")


if __name__ == "__main__":
    main()
