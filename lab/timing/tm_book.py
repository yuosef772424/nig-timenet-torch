"""TIMING-L book: a forecast -> long / cash exposure -> the costed, funded, unlevered account of the basket."""

import numpy as np
import pandas as pd

COST, YEAR, MIN_HIST = 0.0008, 2190, 1080  # per side; bars in 365 days; 180 days of forecasts first


def signal(score: pd.Series, q: float) -> pd.Series:
    """1 when the score is in the top q of its own last 365 days (this bar left out)."""
    edge = score.shift(1).rolling(YEAR, min_periods=MIN_HIST).quantile(1 - q)
    return (score > edge).astype(float).where(edge.notna())


def size(d: dict) -> pd.Series:
    """min(1, usual / present 7-day volatility of the basket); usual = the median of the last 365 days."""
    now = np.log1p(d["mkt"]).shift(1).rolling(42).std()  # row T: returns up to px[T]
    return (now.shift(1).rolling(YEAR, min_periods=MIN_HIST).median() / now).clip(upper=1)


def exposure(sig: pd.Series, hold: int) -> pd.Series:
    """Each signal buys 1 / hold of the capital and keeps it for ``hold`` bars."""
    return sig.fillna(0.0).rolling(hold, min_periods=1).sum() / hold


def account(expo: pd.Series, d: dict, cost: float = COST, late: int = 0) -> pd.DataFrame:
    """Per bar and unit of capital: gross, funding, fee, net. ``late`` trades the same exposure that many bars later."""
    w = d["w"].mul(expo.shift(late).reindex(d["w"].index).fillna(0.0), axis=0)
    r, f = d["ret"].to_numpy(), d["fund"].to_numpy()
    wv = w.to_numpy()
    drift = np.zeros_like(wv)  # what the book holds just before it trades at this bar
    grown = wv * (1 + r)
    drift[1:] = grown[:-1] / (1 + (wv * r).sum(1))[:-1, None]
    fee = np.abs(wv - drift).sum(1) * cost
    gross, fund = (wv * r).sum(1), -(wv * f).sum(1)
    return pd.DataFrame(
        {"gross": gross, "fund": fund, "fee": -fee, "net": gross + fund - fee, "expo": wv.sum(1)}, w.index
    )


def guard(sig: pd.Series, hold: int, d: dict, look: int = 120) -> pd.Series:
    """The signal, only while the book's own paper result (always kept, net of cost) over the last ``look`` days is above 0."""
    paper = account(exposure(sig, hold), d)["net"]
    return sig * (paper.shift(1).rolling(look * 6, min_periods=1).sum() > 0)


def days(net: pd.Series) -> pd.Series:
    return net.groupby(net.index.normalize()).sum()


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * 365**0.5) if x.std() > 0 else 0.0


def block_ci(x: np.ndarray, block: int = 5, draws: int = 4000) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[
        :, :n
    ]
    return tuple(np.quantile(x[i].mean(1), [0.05, 0.95]))


def stats(a: pd.DataFrame) -> dict:
    x = days(a["net"])
    lo, hi = block_ci(x.to_numpy())
    eq = (1 + x).cumprod()
    q = x.groupby(x.index.to_period("Q")).sum()
    s = x.sort_values().iloc[int(len(x) * 0.05) : len(x) - int(len(x) * 0.05)]
    return {
        "day_%": x.mean() * 100,
        "lo": lo * 100,
        "hi": hi * 100,
        "sharpe": sharpe(x),
        "cagr_%": (eq.iloc[-1] ** (365 / len(x)) - 1) * 100,
        "maxdd_%": (1 - eq / eq.cummax().clip(lower=1)).max() * 100,
        "q_pos": int((q > 0).sum()),
        "quarters": len(q),
        "trim_%": s.mean() * 100,
        "expo": a["expo"].mean(),
        "fee_%": a["fee"].sum() / len(x) * 100,
        "fund_%": a["fund"].sum() / len(x) * 100,
    }


def trades(expo: pd.Series, d: dict, cost: float = COST) -> pd.Series:
    """Net return of each run of exposure above 0, per unit of the capital it put in (its mean exposure), entry to flat."""
    a = account(expo, d, cost)
    on = a["expo"] > 1e-9
    run = (on & ~on.shift(1, fill_value=False)).cumsum()
    held = on | on.shift(1, fill_value=False)  # the bar after the last one carries the closing fee
    g = a[held].groupby(run[held])
    return g["net"].sum() / g["expo"].max()


def shifted(expo: pd.Series, d: dict, draws: int = 500) -> np.ndarray:
    """Sharpe of the same exposure series moved in time by a random offset of at least 30 days (circular)."""
    mk = (d["w"] * (d["ret"] - d["fund"])).sum(axis=1).reindex(expo.index).to_numpy()
    e, n, rng = expo.to_numpy(), len(expo), np.random.default_rng(1)
    grp = expo.index.normalize()
    out = []
    for k in rng.integers(180, n - 180, draws):
        s = np.roll(e, k)
        net = s * mk - np.abs(np.diff(s, prepend=0.0)) * COST
        out.append(sharpe(pd.Series(net).groupby(grp).sum()))
    return np.array(out)
