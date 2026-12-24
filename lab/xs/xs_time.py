"""Round MARKETTIME (docs/audit/2026-12-24-markettime/PREREGISTERED.md): WHEN to hold the market. The net of NOCOINS
(each coin scored alone) learns the coin's own 5-day return, the market's move left in, in units of its volatility.
Arm ``market`` also sees the 63 market columns, as inputs and in the gate; arm ``own`` gets zeros in their place.
``python lab/xs/xs_time.py ROOT OUT --arm own|market --seeds 0,1 --epochs N``: 16 quarters, resumed by quarter.
``--pick``: the number of epochs, from days before the first test day only. ``--plant 0.3``: known-answer run."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_dev as V  # noqa: E402
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402

BACK, DAYS_A_STEP, LR, CLIP = M.BACK, 4, 2e-5, 4.0
TRIED = (1, 2, 4, 8, 12, 16, 24)


def target(m: dict, y: pd.DataFrame) -> np.ndarray:
    """The 5-day return over the coin's usual 5-day move (60 days, known at the decision). The market is left in."""
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std() * 5 ** 0.5
    return (y / vol.where(vol > 0)).clip(-CLIP, CLIP).to_numpy(np.float32)


class Panel:
    def __init__(self, root: str, dev: str, plant: float = 0.0):
        xs_official.fetch("master", root)
        V.install("nocoins")
        self.m, self.uni, _, self.x, y = R.prepare(root, Path("."))
        self.mk, self.u, self.dev = M.market(self.m, self.uni).astype(np.float32), self.uni.to_numpy(), dev
        self.lab, self.index = target(self.m, y), y.index
        self.signal = None
        if plant:                                                  # the median coin's 5-day reversal moves the market
            back = np.log(self.m["c"]).diff(5).where(self.uni).median(axis=1)
            z = -(back / back.rolling(250, min_periods=60).std()).clip(-3, 3).to_numpy(np.float32)
            self.signal = np.nan_to_num(z)
            self.lab = self.lab + plant * self.signal[:, None]
        self.u[:BACK] = False

    def fold(self, tr: np.ndarray, market: bool) -> None:
        self.z = self.zm = None
        self.z = torch.from_numpy(R.robust_z(self.x, tr, dtype=np.float16)).to(self.dev)
        zm = R.robust_z(self.mk[:, None], tr)[:, 0] * (1.0 if market else 0.0)
        self.zm = torch.from_numpy(zm).to(self.dev)

    def rows(self, days: np.ndarray, labelled: bool) -> dict[int, np.ndarray]:
        ok = self.u & (np.isfinite(self.lab) if labelled else True)
        return {d: np.flatnonzero(ok[d]) for d in np.flatnonzero(days) if ok[d].sum() >= 20}

    def inputs(self, d: int, c: np.ndarray) -> torch.Tensor:
        v = self.z[d - BACK + 1:d + 1][:, torch.as_tensor(c, device=self.dev)].transpose(0, 1).float()
        mk = self.zm[d - BACK + 1:d + 1].expand(len(v), -1, -1)
        return torch.cat([v, mk, mk], dim=2)                       # once as inputs, once for the gate


def fit(p: Panel, tr: np.ndarray, seed: int, epochs: int, each=None) -> torch.nn.Module:
    from master import MASTER
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MASTER(d_feat=221, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=221, gate_input_end_index=284, beta=5).to(p.dev)
    opt = torch.optim.Adam(net.parameters(), LR, fused=True if p.dev == "cuda" else None)
    rows = p.rows(tr, True)
    lab = {d: torch.from_numpy(p.lab[d, c]).to(p.dev) for d, c in rows.items()}
    days = np.array(list(rows))
    for epoch in range(1, epochs + 1):
        net.train()
        for k in np.array_split(rng.permutation(days), max(1, len(days) // DAYS_A_STEP)):
            out = net(torch.cat([p.inputs(d, rows[d]) for d in k]))
            want = torch.cat([lab[d] for d in k])
            loss = ((out - want) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(net.parameters(), 3.0)
            opt.step()
        if each is not None:
            each(epoch, net)
    return net


def predict(p: Panel, net: torch.nn.Module, days: np.ndarray) -> np.ndarray:
    net.eval()
    out = np.full(p.u.shape, np.nan, np.float32)
    with torch.no_grad():
        for d, c in p.rows(days, False).items():
            out[d, c] = net(p.inputs(d, c)).cpu().numpy()
    return out


def level(a: np.ndarray, u: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.nanmean(np.where(u, a, np.nan), axis=1)


def pick(p: Panel, arm: str, seeds: tuple) -> None:
    """Three half-years that end before 2022-07-01: how much of the coins' moves is explained, by epoch."""
    got = {}
    for start in ("2021-01-01", "2021-07-01", "2022-01-01"):
        a = pd.Timestamp(start)
        b = min(a + pd.DateOffset(months=6), pd.Timestamp("2022-07-01")) - R.GAP
        tr, va = np.asarray(p.index < a - R.GAP), np.asarray((p.index >= a) & (p.index < b))
        p.fold(tr, arm == "market")
        want, flat = np.where(p.u, p.lab, np.nan)[va], np.nanmean(p.lab[tr][p.u[tr]])
        for s in seeds:
            def each(epoch: int, net, s=s, va=va, want=want, start=start, flat=flat) -> None:
                if epoch in TRIED:
                    g = predict(p, net, va)
                    e, w = g[va], level(want, np.isfinite(want))
                    r2 = 1 - np.nansum((want - e) ** 2) / np.nansum((want - flat) ** 2)
                    t = pd.Series(level(e, np.isfinite(e))).corr(pd.Series(w))
                    got[start, s, epoch] = r2
                    print(f"{arm} {start} seed {s} epoch {epoch}: r2 {r2:+.4f}, level with the market {t:+.3f}",
                          flush=True)
            fit(p, tr, s, max(TRIED), each)
    mean = pd.Series(got).groupby(level=2).mean()
    print(f"{arm}: mean r2 by epoch", mean.round(4).to_dict(), "PICK", int(mean.idxmax()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", choices=("own", "market"), required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--plant", type=float, default=0.0)
    a = ap.parse_args()
    p = Panel(a.root, "cuda" if torch.cuda.is_available() else "cpu", a.plant)
    seeds = tuple(map(int, a.seeds.split(",")))
    if a.pick:
        return pick(p, a.arm, seeds)
    for s in seeds:
        out = a.out / f"{a.arm}_s{s}"
        out.mkdir(parents=True, exist_ok=True)
        for q, tr, va, te in list(R.folds(p.index))[:2 if a.plant else None]:
            if (out / f"{q}.npz").exists():
                continue
            t0 = time.time()
            p.fold(tr, a.arm == "market")
            net = fit(p, tr, s, a.epochs)
            g = predict(p, net, va | te)
            if a.plant:
                t = level(g, p.u)[te]
                print(q, "level with the planted signal", round(float(np.corrcoef(t, p.signal[te])[0, 1]), 3),
                      f"{time.time() - t0:.0f} s", flush=True)
                continue
            np.savez_compressed(out / f"{q}.npz", va=g[va], te=g[te])
            print(out.name, q, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
