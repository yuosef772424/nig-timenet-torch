"""Round DIRECTW (docs/audit/2026-12-22-direct/PREREGISTERED_WIDE.md): the repaired model (preset ``direct``, its own
losses and trainer) on the wide daily universe of Round XS1, by depth and seed, one training per quarter.

``python lab/direct/wide_direct.py ROOT OUT --depths 0,1,2,4 --seeds 0,1,2``   (resumes finished quarters)
``... --ridge``: the ridge on the same inputs.   ``... --plant L|N --strength 0.05``: known-answer run.
Input: 60 daily bars x 10 channels a coin, known at the decision (00:00 UTC); label: the 5-day move from the traded
price."""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402

from nig_timenet_torch.core.config import from_dict  # noqa: E402
from nig_timenet_torch.core.seeds import seed_everything  # noqa: E402
from nig_timenet_torch.jobs import rolling as job  # noqa: E402
from nig_timenet_torch.model.architectures import ModelSettings  # noqa: E402
from nig_timenet_torch.model.scalers import fit_scalers  # noqa: E402
from nig_timenet_torch.workflow import flat_run  # noqa: E402

BARS, TARGETS, L2 = 60, ("high", "low", "close"), (1e2, 1e3, 1e4, 1e5, 1e6)


def channels(m: dict) -> np.ndarray:
    """(days, coins, 10): returns and ranges in units of the coin's own 60-day volatility, activity against its own
    60-day median, and the two levels (volatility, turnover)."""
    lc = np.log(m["c"])
    r = lc.diff()
    vol = r.rolling(60, min_periods=40).std()
    lq, ln = np.log(m["qv"].where(m["qv"] > 0)), np.log(m["n"].where(m["n"] > 0))
    f = [r / vol, (np.log(m["h"]) - lc) / vol, (np.log(m["l"]) - lc) / vol, (np.log(m["vwap"]) - lc) / vol,
         lq - lq.rolling(60, min_periods=40).median(), ln - ln.rolling(60, min_periods=40).median(),
         m["tbq"] / m["qv"].where(m["qv"] > 0) - 0.5, m["fund"].shift(2) * 1e3,   # row d - 1 runs past the decision
         np.log(vol), lq.rolling(30, min_periods=25).median()]
    x = np.stack([v.to_numpy(np.float32) for v in f], axis=2)
    x[~np.isfinite(x)] = np.nan
    return x


def xs_z(v: np.ndarray, uni: np.ndarray) -> np.ndarray:
    d = pd.DataFrame(np.where(uni, v, np.nan))
    return d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1), axis=0).fillna(0.0).to_numpy()


def planted(x: np.ndarray, uni: np.ndarray, kind: str) -> np.ndarray:
    """A signal of the inputs with sd about 1 a day. L: turnover against its median 12 days back (linear). N: the sign
    of L times the last return (no linear part)."""
    back = xs_z(np.roll(np.nan_to_num(x[..., 4]), 12, axis=0), uni)
    return back if kind == "L" else xs_z(np.sign(back) * xs_z(np.nan_to_num(x[..., 0]), uni), uni)


class Panel:
    def __init__(self, root: str, dev: str, plant: str = "", strength: float = 0.0):
        m = X.load(root)
        self.uni, self.dev = X.universe(m), dev
        self.index, self.u = self.uni.index, self.uni.to_numpy()
        x = channels(m)
        px = m["px"]
        path = np.stack([(px.shift(-k) / px - 1).to_numpy() for k in range(1, X.HOLD + 1)], axis=2)
        self.vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().to_numpy()
        self.signal = planted(x, self.u, plant) if plant else None
        if plant:
            d = strength * self.vol * X.HOLD ** 0.5 * self.signal
            path = path + d[..., None] * np.arange(1, X.HOLD + 1) / X.HOLD
        self.path = path
        self.high, self.low = ((m[k].shift(-1) / px - 1).to_numpy() for k in ("h", "l"))
        self.x = torch.from_numpy(np.nan_to_num(x)).to(dev)

    def rows(self, days: np.ndarray, labelled: bool) -> tuple[np.ndarray, np.ndarray]:
        ok = self.u & days[:, None] & np.isfinite(self.vol) & (np.nan_to_num(self.vol) > 0)   # the book needs it too
        ok[:BARS] = False
        if labelled:
            ok &= np.isfinite(self.path).all(axis=2) & np.isfinite(self.high) & np.isfinite(self.low)
        return np.nonzero(ok)

    def inputs(self, d: np.ndarray, c: np.ndarray) -> torch.Tensor:
        """(rows, 60, 10 + 1): the last channel is the row's day (the trainer's timestamp group)."""
        d, c = torch.as_tensor(d, device=self.dev), torch.as_tensor(c, device=self.dev)
        back = torch.arange(BARS - 1, -1, -1, device=self.dev)
        w = self.x[d[:, None] - back, c[:, None]]
        return torch.cat([w, d[:, None, None].float().expand(-1, BARS, 1)], dim=2)

    def labels(self, d: np.ndarray, c: np.ndarray) -> dict:
        v = {"close": self.path[d, c, 0], "high": self.high[d, c], "low": self.low[d, c]}
        y = {f"y_{t}_reg": 100 * v[t] for t in TARGETS} | {f"y_{t}_class": (v[t] > 0) * 1.0 for t in TARGETS}
        y["path_close"] = self.path[d, c]
        return {k: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev) for k, a in y.items()}


def settings(depth: int, seed: int, dev: str, epochs: int):
    t = {"epochs": epochs, "lr": 1e-4, "weight_decay": 0.01, "batch_size": 1024, "steps_per_execution": 32,
         "early_stop": {"patience": 3}, "cross_section_loss": "rank_ic", "objectives": "branched",
         "decision_loss": "payoff", "grad_clip_norm": 1.0, "lr_schedule": "cosine", "ema_decay": 0.999,
         "selection_metric": "val_rank_ic_close_path",
         "target_options": {"close": {"relative": "scaled", "risk_scaled": True, "path_bar": 5}}}
    top = {k: t.pop(k) for k in ("batch_size", "lr")}
    c = {**top, "device": dev, "artifact": "none", "run_dir": "none", "architecture": "modular",
         "split": {"cross_section": True}, "train": t,
         "rolling": {"train_span": "1095D", "test_span": "90D", "step": "90D", "embargo": "7D"},   # not used here
         "model_overrides": {"preset": ["relative", "direct"], "overrides": {
             "stem.d_model": 32, "stem.tail_bars": BARS, "towers.mean.width": 64, "towers.mean.depth": depth,
             "towers.mean.kind": "skip_mlp" if depth else "mlp"}}}
    rs = job.run_settings(from_dict(job.RollingConfig, c), "0" * 40)
    return dataclasses.replace(rs, train=dataclasses.replace(rs.train, seed=seed))


def day_ic(p: np.ndarray, y: np.ndarray, d: np.ndarray) -> float:
    r = pd.DataFrame({"p": p, "y": y}).groupby(d).rank()
    return float(r.groupby(d).apply(lambda g: g["p"].corr(g["y"])).mean())


def fit_net(pan: Panel, q, tr, va, te, depth: int, seed: int, epochs: int,
            keep: Path | None = None, change=None, last: bool = False) -> tuple[np.ndarray, dict]:
    """``last``: train every epoch and keep the last weights; the validation days are recorded and choose nothing.
    ``change(trainer)``: called once before the fit, after the scalers (another loss; None = this model's own)."""
    (d1, c1), (d2, c2), (d3, c3) = pan.rows(tr, True), pan.rows(va, True), pan.rows(te, False)
    rs = settings(depth, seed, pan.dev, epochs)
    if last:
        stop = dataclasses.replace(rs.train.early_stop, patience=epochs, restore_best_weights=False)
        rs = dataclasses.replace(rs, train=dataclasses.replace(rs.train, early_stop=stop))
    seed_everything(seed)
    x1, y1 = pan.inputs(d1, c1), pan.labels(d1, c1)
    trainer = flat_run.make_trainer(rs, ModelSettings("modular", rs.model.overrides), TARGETS, BARS, x1.shape[2],
                                    torch.device(pan.dev))
    fit_scalers(trainer.model, x1[..., :-1], y1, groups=x1[:, -1, -1].round().long())
    if change is not None:
        change(trainer)
    t0 = time.time()
    res = trainer.fit(x1, y1, pan.inputs(d2, c2), pan.labels(d2, c2), flat_run.fit_settings_of(rs))
    trainer.model.eval()
    out = np.empty(len(d3), np.float32)
    x3 = pan.inputs(d3, c3)
    with torch.no_grad():
        for cut in np.split(np.arange(len(d3)), np.flatnonzero(np.diff(d3)) + 1):   # one day at a time: whole groups
            out[cut] = trainer.model(x3[cut[0]:cut[-1] + 1])["y_close"].reshape(-1).cpu().numpy()
    if keep is not None:
        torch.save(trainer.model.state_dict(), keep)               # the frozen model, for a holdout
    more = {"val_by_epoch": [round(float(h["val_selection_metric"]), 4) for h in res.history]} if last else {}
    return _grid(pan, out, d3, c3), {**more, "val_ic": float(res.best_value), "best_epoch": res.best_epoch,
                                     "epochs": res.epochs_done, "rows": len(d1), "s": round(time.time() - t0)}


def fit_ridge(pan: Panel, q, tr, va, te) -> tuple[np.ndarray, dict]:
    parts = {}
    for k, (days, lab) in {"tr": (tr, True), "va": (va, True), "te": (te, False)}.items():
        d, c = pan.rows(days, lab)
        x = pan.inputs(d, c)[..., :-1].reshape(len(d), -1)
        g = torch.as_tensor(np.unique(d, return_inverse=True)[1], device=pan.dev)
        n = torch.bincount(g).float()[:, None]
        x = x - (torch.zeros(len(n), x.shape[1], device=pan.dev).index_add_(0, g, x) / n)[g]
        s = pd.Series(pan.path[d, c, -1] / pan.vol[d, c])
        parts[k] = (x, s.sub(s.groupby(d).transform("mean")).to_numpy(), d, c)
    x, y, _, _ = parts["tr"]
    sd, lim = x.std(0) + 1e-9, 5 * y.std()
    xs, ys = (x / sd).clamp(-10, 10), torch.as_tensor(np.clip(y, -lim, lim), device=pan.dev)
    xx, xy = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=pan.dev), 0
    for i in range(0, len(xs), 50000):
        b = xs[i:i + 50000].double()
        xx, xy = xx + b.T @ b, xy + b.T @ ys[i:i + 50000]
    best = (-9.0, None, None)
    for lam in L2:
        w = torch.linalg.solve(xx + lam * torch.eye(len(xx), dtype=torch.float64, device=pan.dev), xy).float()
        xv, yv, dv, _ = parts["va"]
        ic = day_ic(((xv / sd).clamp(-10, 10) @ w).cpu().numpy(), yv, dv)
        best = max(best, (ic, lam, w), key=lambda b: b[0])
    xt, _, d, c = parts["te"]
    return _grid(pan, ((xt / sd).clamp(-10, 10) @ best[2]).cpu().numpy(), d, c), {"val_ic": best[0], "l2": best[1]}


def _grid(pan: Panel, p: np.ndarray, d: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = np.full(pan.u.shape, np.nan, np.float32)
    out[d, c] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--depths", default="0,1,2,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--ridge", action="store_true")
    ap.add_argument("--plant", default="", choices=["", "L", "N"])
    ap.add_argument("--strength", type=float, default=0.05)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pan = Panel(a.root, dev, a.plant, a.strength)
    folds = [f for f in R.folds(pan.index) if f[0] >= pd.Period(R.JUDGED[0], "Q")][:a.quarters]
    arms = [("RIDGE", None, 0)] if a.ridge else [(f"D{d}_s{s}", int(d), int(s)) for s in a.seeds.split(",")
                                                 for d in a.depths.split(",")]
    for name, depth, seed in arms:
        out = Path(a.out) / (name + (f"_{a.plant}{a.strength}" if a.plant else ""))
        out.mkdir(parents=True, exist_ok=True)
        for q, tr, va, te in folds:
            if (out / f"{q}.json").exists():
                continue
            s, info = fit_ridge(pan, q, tr, va, te) if a.ridge else fit_net(pan, q, tr, va, te, depth, seed, a.epochs)
            if a.plant:
                k = np.isfinite(s)
                info["planted_ic"] = day_ic(s[k], pan.signal[k], np.nonzero(k)[0])
            np.save(out / f"{q}.npy", s[te])
            (out / f"{q}.json").write_text(json.dumps(info), encoding="utf-8")
            print(out.name, q, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
