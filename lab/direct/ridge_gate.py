"""Round DIRECT part 2 (docs/audit/2026-12-22-direct/PREREGISTERED.md): is there anything linear to read on the real artifact?
A ridge on the last 32 bars (each channel less its timestamp mean) against the 5-bar move scaled by the coin's own trailing
volatility and centred in the bar, on the seven walk-forward folds; and the same with labels shuffled inside each bar.
``python lab/direct/ridge_gate.py CONFIG ARTIFACT OUT.json [--draws 100]`` (CONFIG: the rolling job's JSON)."""

import argparse
import json
import tempfile

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as job
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow.rolling import rolling_folds

L2 = (1e2, 1e3, 1e4, 1e5, 1e6)
COST = 0.0008


def trailing_vol(ds: dict, bars: int = 42) -> np.ndarray:
    lc, out = ds["last_candles"], np.full(len(ds["last_candles"]), np.nan)
    for b in ds["asset_bounds"]:
        s = slice(b["start"], b["end"])
        out[s] = pd.Series(np.log(np.asarray(lc[s, 2], float))).diff().rolling(bars, min_periods=10).std().to_numpy()
    return np.clip(out, 0.002, 0.08)


class Bars:
    """Rows of one split, by timestamp: demean and rank inside a bar."""

    def __init__(self, t: np.ndarray, dev: str):
        _, inv = np.unique(t, return_inverse=True)
        self.inv = torch.as_tensor(inv, device=dev)
        self.n = torch.bincount(self.inv).double()

    def demean(self, v: torch.Tensor) -> torch.Tensor:
        tot = torch.zeros(len(self.n), v.shape[1], dtype=v.dtype, device=v.device).index_add_(0, self.inv, v)
        return v - (tot / self.n[:, None].to(v.dtype))[self.inv]

    def rank(self, v: torch.Tensor) -> torch.Tensor:
        """Centred ranks inside the bar, per column (ties by position)."""
        order = torch.argsort(v, dim=0, stable=True)
        order = torch.gather(order, 0, torch.argsort(self.inv[order], dim=0, stable=True))
        pos = torch.empty_like(order).scatter_(
            0, order, torch.arange(len(v), device=v.device)[:, None].expand_as(order)
        )
        return self.demean(pos.double())

    def ic(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(columns,) the mean over bars of the rank IC."""
        ra, rb = self.rank(a), self.rank(b)
        s = [
            torch.zeros(len(self.n), a.shape[1], dtype=torch.float64, device=a.device).index_add_(0, self.inv, x)
            for x in (ra * rb, ra * ra, rb * rb)
        ]
        return (s[0] / (s[1] * s[2]).sqrt())[self.n >= 5].mean(0)


def legs(score: np.ndarray, move: np.ndarray, vol: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    """Top 1 minus bottom 1 a bar, held 5 bars, sized by inverse volatility: per bar the mean of its two legs."""
    d = pd.DataFrame({"s": score, "r": move, "w": np.clip(np.nanmean(vol) / vol, 0.2, 5), "t": t})
    g = d.groupby("t")["s"]
    a, b = d.loc[g.idxmax()], d.loc[g.idxmin()]
    gross = (a["w"].to_numpy() * a["r"].to_numpy() - b["w"].to_numpy() * b["r"].to_numpy()) / 2
    size = (a["w"].to_numpy() + b["w"].to_numpy()) / 2
    return pd.DataFrame({"gross": gross, "net": gross - 2 * COST * size}, index=pd.to_datetime(a["t"].to_numpy()))


def fold(ds: dict, idx: dict, draws: int, dev: str, tail: int = 32) -> dict:
    vol, rng = trailing_vol(ds), np.random.default_rng(0)
    parts, sd = {}, None
    for k in ("train", "val", "test"):
        ix = np.asarray(idx[k])
        t = ds["last_candles"][ix, 3].astype("int64")
        ok = np.isfinite(vol[ix])
        ix, t = ix[ok], t[ok]
        bars = Bars(t, dev)
        x = torch.as_tensor(np.asarray(ds["X_4h"][ix][:, -tail:], dtype=np.float32).reshape(len(ix), -1), device=dev)
        x = bars.demean(torch.nan_to_num(x))
        sd = x.std(0) + 1e-9 if sd is None else sd
        y = bars.demean(torch.as_tensor(ds["path_close"][ix, 4] / vol[ix], device=dev).double()[:, None])
        parts[k] = (bars, (x / sd).clamp(-10, 10), y, ix, t)
    bars, x, y, _, t = parts["train"]
    lim = 5 * y.std()
    first = np.argsort(t, kind="stable")  # shuffle inside the bar: one permutation per draw
    cols = [y]
    for _ in range(draws):
        order = np.lexsort((rng.random(len(t)), t))
        p = np.empty(len(t), dtype=np.int64)
        p[first] = order
        cols.append(y[torch.as_tensor(p, device=dev)])
    ys = torch.cat(cols, 1).clamp(-lim, lim)
    xx, xy = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=dev), None
    for i in range(0, len(x), 20000):
        xb = x[i : i + 20000].double()
        xx += xb.T @ xb
        xy = xb.T @ ys[i : i + 20000] if xy is None else xy + xb.T @ ys[i : i + 20000]
    betas = torch.stack(
        [torch.linalg.solve(xx + lam * torch.eye(len(xx), device=dev, dtype=torch.float64), xy) for lam in L2]
    )
    vb, vx, vy, _, _ = parts["val"]
    val = torch.stack([vb.ic(vx.double() @ b, vy.expand(-1, b.shape[1])) for b in betas])
    best = val.argmax(0)  # the penalty by validation, for every draw alike
    beta = betas[best, :, torch.arange(betas.shape[2], device=dev)].T
    tb, tx, ty, ix, t = parts["test"]
    pred = tx.double() @ beta
    ic = tb.ic(pred, ty.expand(-1, pred.shape[1])).cpu().numpy()
    book = legs(pred[:, 0].cpu().numpy(), ds["path_close"][ix, 4], vol[ix], t)
    return {
        "ic": ic,
        "l2": L2[int(best[0])],
        "val_ic": float(val[best[0], 0]),
        "book": book,
        "features": x.shape[1],
        "rows": {k: len(v[3]) for k, v in parts.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("artifact")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=100)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with open(a.config, encoding="utf-8") as f:
        c = json.load(f)
    c = c["config"] if "config" in c else c
    c.update(device=dev, run_dir=tempfile.mkdtemp(), artifact=a.artifact)
    cfg = from_dict(job.RollingConfig, c)
    rs = job.run_settings(cfg, "0" * 40)
    art, ro = run_common.load_data(rs), job.rolling_settings(cfg)
    res = []
    for f in rolling_folds(art.dataset, ro):
        run = rolling_run._fold_run(rs, ro, art, f, 0, c["run_dir"], c["run_dir"])
        r = fold(run.dataset, run.idx, a.draws, dev)
        res.append(r)
        print(
            f"fold {len(res)} rows {r['rows']} inputs {r['features']} l2 {r['l2']:.0e} val IC {r['val_ic']:+.4f} test IC "
            f"{r['ic'][0]:+.4f} | shuffled 5 / 95 % {np.quantile(r['ic'][1:], 0.05):+.4f} "
            f"{np.quantile(r['ic'][1:], 0.95):+.4f} | a leg, bp: gross {r['book']['gross'].mean() * 1e4:+.1f} net "
            f"{r['book']['net'].mean() * 1e4:+.1f}",
            flush=True,
        )
    ic = np.mean([r["ic"] for r in res], axis=0)
    band = float(np.quantile(ic[1:], 0.95))
    print(
        f"ALL: test IC {ic[0]:+.4f}, 95 % point of {a.draws} shuffled {band:+.4f} -> "
        f"{'something to read' if ic[0] > band else 'NOTHING LINEAR TO READ'}"
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ic": float(ic[0]),
                "band95": band,
                "folds": [
                    {
                        "ic": float(r["ic"][0]),
                        "val_ic": r["val_ic"],
                        "l2": r["l2"],
                        "gross_bp": float(r["book"]["gross"].mean() * 1e4),
                        "net_bp": float(r["book"]["net"].mean() * 1e4),
                    }
                    for r in res
                ],
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
