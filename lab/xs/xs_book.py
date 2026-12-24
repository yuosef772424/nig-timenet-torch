"""XS1 book: one signal matrix (day x coin) -> a beta-neutral, overlapping, costed book. The same for every arm."""
import numpy as np
import pandas as pd

SHARE, CAP, COST, HOLD = 0.10, 0.05, 0.0008, 5


def risk(m: dict, uni: pd.DataFrame, window: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Volatility and beta to the basket of every coin on every row."""
    least = window * 2 // 3
    r = np.log(m["c"]).diff()
    vol = r.rolling(window, min_periods=least).std().to_numpy()
    basket = r.where(uni).mean(axis=1)
    beta = r.rolling(window, min_periods=least).cov(basket)
    return vol, beta.div(basket.rolling(window, min_periods=least).var(), axis=0).to_numpy()


def weights(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, share: float = SHARE, hold: int = HOLD,
            window: int = 60, stay: float = 0.0, known: tuple | None = None) -> pd.DataFrame:
    """``window``: the rows of the volatility and the beta (60 = 60 days of a daily signal). ``stay``: a coin that is
    held leaves only when it falls out of the best (or worst) ``stay`` of the coins; its place goes to the best one
    not held. 0 = every row starts anew. ``known``: the output of ``risk`` for the same ``uni``, to compute it once."""
    vol, beta = known or risk(m, uni, window)
    s = sig.where(uni).to_numpy()
    out, had = np.zeros(s.shape), [np.array([], int)] * 2
    for d in range(len(s)):
        ok = np.flatnonzero(np.isfinite(s[d]) & np.isfinite(vol[d]) & np.isfinite(beta[d]) & (vol[d] > 0))
        k = int(round(len(ok) * share))
        if k < 4:
            continue
        order = ok[np.argsort(s[d, ok], kind="stable")]
        legs, sides = [], [order[-k:], order[:k]]
        if stay:
            wide = int(round(len(ok) * stay))
            for i, best in enumerate((order[::-1], order)):
                old = best[:wide][np.isin(best[:wide], had[i])][:k]
                sides[i] = np.concatenate([old, best[~np.isin(best, old)][:k - len(old)]])
            had = sides
        for j in sides:
            w = 1 / vol[d, j]
            w = np.minimum(w / w.sum() * 0.5, CAP)
            legs.append((j, w, max(float((w * beta[d, j]).sum()), 0.05)))
        low = min(legs[0][2], legs[1][2])
        for sign, (j, w, b) in zip((1, -1), legs, strict=True):
            out[d, j] = sign * w * low / b
    return pd.DataFrame(out, sig.index, sig.columns).rolling(hold, min_periods=1).mean()


def pnl(w: pd.DataFrame, m: dict, cost: float = COST, px: pd.DataFrame | None = None) -> pd.DataFrame:
    """Day rows: gross, funding, cost, net. A coin that stops trading earns 0 from then on and is closed at cost."""
    px = m["px"] if px is None else px
    ret = (px.shift(-1) / px - 1).fillna(0.0)
    gross, fund = (w * ret).sum(axis=1), -(w * m["fund"]).sum(axis=1)
    fee = w.diff().abs().sum(axis=1) * cost
    return pd.DataFrame({"gross": gross, "fund": fund, "cost": -fee, "net": gross + fund - fee}).iloc[:-1]


def block_ci(x: np.ndarray, block: int = 5, draws: int = 2000) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    idx = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    return tuple(np.quantile(x[idx[:, :n]].mean(axis=1), [0.05, 0.95]))


def rank_ic(sig: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    both = sig.notna() & y.notna()
    return sig.where(both).rank(axis=1).corrwith(y.where(both).rank(axis=1), axis=1)


def read(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, y: pd.DataFrame, start: str, end: str) -> dict:
    w = weights(sig, m, uni)
    p = pnl(w, m).loc[start:end]
    x, r = p["net"], (m["px"].shift(-1) / m["px"] - 1).where(uni).mean(axis=1).loc[p.index]
    eq, q = (1 + x).cumprod(), x.groupby(x.index.to_period("Q")).sum()
    lo, hi = block_ci(x.to_numpy())
    return {"ic": rank_ic(sig.where(uni), y).loc[start:end].mean(), "gross_%/day": p["gross"].mean() * 100,
            "fund": p["fund"].mean() * 100, "cost": p["cost"].mean() * 100, "net_%/day": x.mean() * 100,
            "ci_lo": lo * 100, "ci_hi": hi * 100,
            "sr_day": x.mean() / x.std(), "sr_year": x.mean() / x.std() * 365 ** 0.5,
            "maxdd_%": (1 - eq / eq.cummax()).max() * 100, "q_pos": f"{int((q > 0).sum())}/{len(q)}",
            "beta": np.polyfit(r, x, 1)[0], "turnover": -p["cost"].mean() / COST,
            "coins_a_side": (w.loc[p.index] > 0).sum(axis=1).mean()}
