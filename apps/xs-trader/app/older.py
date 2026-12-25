"""Two older models that only propose coins to buy: PANEL (GRU, reads each coin against the others) and IR (causal convolutions,
with RSI, the stochastic and the volume). They judge the 4 h candles closed by a moment and forecast the next 8 hours.

NumPy alone; ``model/older.npz`` holds the weights of the last walk-forward fold (two seeds each, trained on candles up to
December 2025). ``tests/test_older_as_research.py`` compares the forecasts with those recorded when they were tested."""
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parents[1] / "model" / "older.npz"
NAMES, SEEDS, BARS, WARM, KERNELS = ("panel", "ir"), (0, 1), 32, 100, (3, 5, 9, 17)
# PANEL's own rule: buy every coin whose forecast reaches the line of the seed (the 90th percentile of its validation forecasts,
# 2025-01-30 .. 2025-12-14; the exact one, ``docs/audit/2026-12-24-pick/panel_lines.json``), every four hours, for eight hours
LINES, SPAN = (0.00163205, 0.00096149), 2
TOP = 0.95                                                         # a standing from here on is a nomination: the top 5 %


def load(file: Path = MODEL) -> tuple[dict, list[str]]:
    z = np.load(file)
    w: dict = {f"{n}{s}": {} for n in NAMES for s in SEEDS}
    for k in z.files:
        if k != "coins":
            name, part = k.split("/")
            w[name][part] = z[k].astype(np.float32)
    return w, [str(c) for c in z["coins"]]


# ---------------------------------------------------------------- what they see
def smooth(x: np.ndarray, a: float) -> np.ndarray:
    out = np.zeros(len(x))
    for i in range(1, len(x)):
        out[i] = (1 - a) * out[i - 1] + a * x[i]
    return out


def sliding(x: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` values up to each place (NaN before the first)."""
    return np.lib.stride_tricks.sliding_window_view(np.r_[np.full(n - 1, np.nan), x], n)


def channels(r: np.ndarray) -> np.ndarray:
    """``r``: whole candles (time, open, high, low, close, turnover) of one coin -> 7 numbers a candle; the first has none."""
    h, lo, c, v = r[1:, 2], r[1:, 3], r[1:, 4], r[:, 5]
    before = r[:-1, 4]
    d = np.r_[0, np.diff(r[:, 4])]
    up, dn = smooth(d.clip(min=0), 1 / 14), smooth((-d).clip(min=0), 1 / 14)
    rsi = np.where(up + dn > 0, up / np.where(up + dn > 0, up + dn, 1), .5)
    top, bot = sliding(r[:, 2], 14).max(1), sliding(r[:, 3], 14).min(1)
    with np.errstate(invalid="ignore"):
        raw = np.where(top > bot, (r[:, 4] - bot) / np.where(top > bot, top - bot, 1), np.where(np.isnan(top), np.nan, .5))
    k = sliding(raw, 3).mean(1)
    vol = np.r_[np.nan, (np.log1p(v) - np.log1p(np.r_[np.nan, sliding(v, 30).mean(1)[:-1]]))[1:]].clip(-5, 5)
    return np.stack([np.log(h / before), np.log(lo / before), np.log(c / before), 2 * rsi[1:] - 1, 2 * k[1:] - 1,
                     2 * sliding(k, 3).mean(1)[1:] - 1, vol[1:]], axis=1)


def windows(rows: dict, coins: list[str], end: int, bar: int, moves: bool = False) -> tuple[list[str], np.ndarray]:
    """The last 32 candles closed by ``end`` of every coin that has them all, with the candles its averages need.
    ``moves``: only the three channels of PANEL."""
    names, out = [], []
    for c in coins:
        r = rows.get(c, np.empty((0, 6)))
        r = r[np.searchsorted(r[:, 0], end - (BARS + WARM + 1) * bar):np.searchsorted(r[:, 0], end)]
        if len(r) == BARS + WARM + 1 and (np.diff(r[:, 0]) == bar).all() and r[-1, 5] > 0:
            names.append(c)
            out.append(np.log(r[-BARS:, 2:5] / r[-BARS - 1:-1, 4:5]) if moves else channels(r)[-BARS:])
    return names, np.array(out, np.float32).reshape(-1, BARS, 3 if moves else 7)


# ---------------------------------------------------------------- the network
def gelu(x: np.ndarray) -> np.ndarray:
    """x times the normal distribution function (Abramowitz and Stegun 7.1.26: off by less than 1.5e-7)."""
    a = np.abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * a)
    tail = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * np.exp(-a * a)
    return x * np.where(x > 0, 1 - tail / 2, tail / 2)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def forecast(x: np.ndarray, w: dict) -> np.ndarray:
    """``x``: all coins of one moment x 32 candles x channels -> the forecast move over the next 8 hours."""
    def lin(v, name):
        return v @ w[name + ".weight"].T + w[name + ".bias"]

    def rms(v, name):
        return w[name + ".scale"] * v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-6)

    def batch(v, name):
        return (v - w[name + ".moving_mean"]) / np.sqrt(w[name + ".moving_variance"] + 1e-3) * w[name + ".gamma"] + w[name + ".beta"]

    def symlog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    n = len(w["input_scaler.mean"])
    x = ((x[..., :n] - w["input_scaler.mean"]) / w["input_scaler.std"]).clip(-5, 5)
    if len(w["instance_norm.gamma"]) == 4 * n:                     # PANEL: each coin against the others, candle by candle
        mid = np.broadcast_to(x.mean(0), x.shape)
        dev = x - mid
        x = np.concatenate([x, dev, dev / np.sqrt((dev * dev).mean(0) + 1e-6), mid], -1)
    mean, sd = x.mean(1, keepdims=True), np.sqrt(x.var(1, keepdims=True) + 1e-4)
    z = 4 * np.tanh((x - mean) / sd / 4) * w["instance_norm.gamma"] + w["instance_norm.beta"]
    stats = batch(np.concatenate([symlog(mean[:, 0]), np.log(sd[:, 0]).clip(-8, 8)], -1), "stats_bn")
    share = softmax(lin(np.concatenate([z[:, -1], np.abs(np.diff(z, axis=1)).mean(1)], -1), "decomp.gate"))
    trend = np.zeros_like(z)
    for i, k in enumerate(KERNELS):
        total = np.cumsum(np.concatenate([np.repeat(z[:, :1], k, 1), z], 1), 1, dtype=np.float64)
        trend += share[:, i, None, None] * ((total[:, k:] - total[:, :-k]) / k).astype(np.float32)
    level = batch(symlog(x).clip(-8, 8), "level_bn")
    h = lin(np.concatenate([trend, z - trend, level], -1), "step_proj")
    for i in range(1, 9):
        if f"gru_{i}.cell.weight_ih_l0" in w:
            h = h + gru(rms(h, f"gru_norm_{i}"), w, f"gru_{i}.cell.")
        elif f"tcn_conv_{i}.weight" in w:
            v, gap = rms(h, f"tcn_norm_{i}"), 2 ** (i - 1)
            v = np.concatenate([np.zeros((len(v), 2 * gap, v.shape[2]), v.dtype), v], 1)
            kern = w[f"tcn_conv_{i}.weight"]
            h = h + gelu(sum(v[:, j * gap:j * gap + BARS] @ kern[:, :, j].T for j in range(3)) + w[f"tcn_conv_{i}.bias"])
    h = rms(h, "final_norm")
    pool = (softmax(h @ w["attn_pool.query"] / np.sqrt(h.shape[-1]))[..., None] * h).sum(1)
    out = gelu(lin(np.concatenate([h[:, -1], pool, gelu(lin(stats, "stats_proj"))], -1), "readout_fc"))
    out = rms(out + lin(np.concatenate([z, level], -1).reshape(len(z), -1), "linear_path"), "trunk_norm")
    v = lin(out, "nig_close.fc")
    return lin(v * sigmoid(v), "nig_close.out")[:, 0] * w["nig_close.label_scale"]


def gru(x: np.ndarray, w: dict, at: str) -> np.ndarray:
    s, out = np.zeros((len(x), x.shape[2]), x.dtype), []
    for t in range(x.shape[1]):
        ri, zi, ni = np.split(x[:, t] @ w[at + "weight_ih_l0"].T + w[at + "bias_ih_l0"], 3, -1)
        rh, zh, nh = np.split(s @ w[at + "weight_hh_l0"].T + w[at + "bias_hh_l0"], 3, -1)
        keep = sigmoid(zi + zh)
        s = keep * s + (1 - keep) * np.tanh(ni + sigmoid(ri + rh) * nh)
        out.append(s)
    return np.stack(out, 1)


def judge(rows: dict, end: int, bar: int, net: tuple[dict, list[str]]) -> dict[str, dict[str, float]]:
    """Each model's forecast for every coin it knows (the mean of its two seeds), as a fraction."""
    names, x = windows(rows, net[1], end, bar)
    if len(names) < 20:                                            # PANEL compares coins: too few say nothing
        return {n: {} for n in NAMES}
    return {n: dict(zip(names, np.mean([forecast(x, net[0][f"{n}{s}"]) for s in SEEDS], axis=0).tolist(), strict=True)) for n in NAMES}


def standing(rows: dict, end: int, bar: int, net: tuple[dict, list[str]]) -> dict[str, dict[str, float]]:
    """For every judged coin its place in each model's order, from 0 (weakest) to 1 (strongest)."""
    out: dict = {}
    for n, mu in judge(rows, end, bar, net).items():
        for i, c in enumerate(sorted(mu, key=lambda c: mu[c])):
            out.setdefault(c, {})[n] = round((i + .5) / len(mu), 4)
    return out


def timing(rows: dict, end: int, bar: int, net: tuple[dict, list[str]]) -> tuple[list[dict], int]:
    """PANEL's own rule at ``end``: all judged coins, the strongest forecast first, and how many the broader seed buys. ``weight``: the
    share of half the capital (two groups of trades are open at a time): one place a known coin, half of it from each seed."""
    names, x = windows(rows, net[1], end, bar, moves=True)
    if len(names) < 20:
        return [], 0
    mu = np.stack([forecast(x, net[0][f"panel{s}"]) for s in SEEDS])
    over = mu >= np.array(LINES)[:, None]
    power = (mu / np.array(LINES)[:, None]).mean(0)
    last = [float(rows[c][np.searchsorted(rows[c][:, 0], end) - 1, 4]) for c in names]
    out = [{"coin": names[j], "mu": float(mu[:, j].mean()), "seeds": int(over[:, j].sum()),
            "weight": float(over[:, j].mean() / len(net[1])), "score": None, "risk": None, "plain": 0.0, "dropped": False, "atr": 0.0,
            "close": last[j], "turn": float(power[j]), "by": ["panel"] if over[:, j].any() else []}
           for j in np.argsort(-power, kind="stable")]
    return out, int(over.sum(1).max())
