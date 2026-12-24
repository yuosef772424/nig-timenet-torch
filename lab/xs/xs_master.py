"""XS1 arm MASTER: the official module and loss, one training per test quarter.
``python lab/xs/xs_master.py ROOT OUT --seed 0 [--epochs 60] [--quarters 8] [--early | --shuffle]``; resumes finished
quarters. ``--early``: the eight quarters before the judged span. ``--shuffle``: training labels permuted inside each
day (the test must then find nothing). ``--hold K``: Round HOLDCOIN, fold K of the coins is kept out of everything the
training sees and is scored with the others. ``--h8``: Round H8, 4 h candles, a decision every 8 h, the next 8 h as
the label. ``--group N``: N rows in one step (3 = a day of 8 h rows), only for a net that scores each coin alone
(xs_dev.py nocoins). Give each its own OUT."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_h8  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402

BACK = 8


def market(m: dict, uni: pd.DataFrame) -> np.ndarray:
    """MASTER's 63 gate inputs: for three indices the return and the turnover, now and over 5 to 60 days."""
    r = m["c"].pct_change()
    cols = []
    for ret, amt in ((r["BTCUSDT"], m["qv"]["BTCUSDT"]), (r["ETHUSDT"], m["qv"]["ETHUSDT"]),
                     (r.where(uni).mean(axis=1), m["qv"].where(uni).sum(axis=1))):
        cols.append(ret)
        for d in (5, 10, 20, 30, 60):
            a, b = ret.rolling(d), amt.rolling(d)
            cols += [a.mean(), a.std(), b.mean() / amt, b.std() / amt]
    return np.stack([c.to_numpy() for c in cols], axis=1)


def shuffled(lab: torch.Tensor, u: np.ndarray, seed: int) -> torch.Tensor:
    """The labels of each day permuted among that day's labelled coins of the universe."""
    rng, out = np.random.default_rng(seed), lab.clone()
    for d in range(len(lab)):
        k = np.flatnonzero(u[d] & np.isfinite(lab[d].numpy()))
        out[d, k] = lab[d, rng.permutation(k)]
    return out


def fold_of(coins: pd.Index, n: int = 5) -> np.ndarray:
    """The fold (0 .. n - 1) of each coin: a fixed random split of the sorted names."""
    out = np.empty(len(coins), int)
    out[np.random.default_rng(2026).permutation(len(coins))] = np.arange(len(coins)) % n
    return out[np.argsort(np.argsort(coins.to_numpy(str), kind="stable"), kind="stable")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--early", action="store_true")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--hold", type=int, default=-1, choices=range(-1, 5))
    ap.add_argument("--h8", action="store_true")
    ap.add_argument("--group", type=int, default=1)
    a = ap.parse_args()
    xs_official.fetch("master", a.root)
    from base_model import drop_extreme, zscore
    from master import MASTER
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / (f"master_s{a.seed}" + (f"_h{a.hold}" if a.hold >= 0 else ""))
    out.mkdir(parents=True, exist_ok=True)
    m, uni, _, x, y = xs_h8.cached(a.root) if a.h8 else R.prepare(a.root, out)
    seen = fold_of(uni.columns) != a.hold                          # all coins unless --hold
    mk = market(m, uni & seen)                                     # Bitcoin and Ether stay: they are indices there
    if not a.h8:                                                   # three times the rows: the market stays apart
        x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
        x[~np.isfinite(x)] = np.nan
    lab, u = torch.tensor(y.to_numpy(np.float32)), uni.to_numpy()
    if a.shuffle:
        lab = shuffled(lab, u, a.seed)
    first = pd.Period(R.JUDGED[0], "Q")
    folds = [f for f in R.folds(y.index) if (f[0] < first) == a.early]
    for q, tr, va, te in folds[-a.quarters:]:
        done = out / f"{q}.npy"
        if done.exists():
            continue
        rows = slice(None) if not a.h8 else slice(0, int(np.flatnonzero(te)[-1]) + 1)
        kind = np.float16 if a.h8 else np.float32                  # clipped to 3: half precision keeps 0.002
        z = torch.from_numpy(R.robust_z(x[rows], tr[rows], None if seen.all() else seen, kind)).to(dev)
        zm = torch.from_numpy(R.robust_z(mk[rows, None].astype(np.float32), tr[rows])[:, 0]).to(dev) if a.h8 else None
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                     gate_input_start_index=158, gate_input_end_index=221, beta=5).to(dev)
        if a.group > 1 and "forward" not in vars(net.layers[3]):
            raise SystemExit("--group mixes the coins of several moments: only for xs_dev.py nocoins")
        opt = torch.optim.Adam(net.parameters(), 1e-5, fused=True if a.h8 and dev == "cuda" else None)

        def day(d: int, coins: np.ndarray, z=z, zm=zm) -> torch.Tensor:
            v = z[d - BACK + 1:d + 1][:, coins].transpose(0, 1)
            return v if zm is None else torch.cat([v.float(), zm[d - BACK + 1:d + 1].expand(len(v), -1, -1)], dim=2)

        def predict(days: np.ndarray, net=net) -> dict[int, np.ndarray]:
            net.eval()
            with torch.no_grad():
                return {d: net(day(d, np.flatnonzero(u[d]))).cpu().numpy() for d in days if u[d].sum() >= 20}

        days = np.flatnonzero(tr & ((u & seen).sum(axis=1) >= 40))
        t0, ready = time.time(), {}
        for d in days:                          # once, on the card: 1.28 times faster on an L4, same weights
            c = np.flatnonzero(u[d] & seen & np.isfinite(lab[d].numpy()))
            keep, v = drop_extreme(lab[d][c])
            ready[d] = torch.from_numpy(c[keep.numpy()]).to(dev), zscore(v).to(dev)
        steps = [days[i:i + a.group] for i in range(0, len(days), a.group)]
        for epoch in range(a.epochs):
            net.train()
            tot = torch.zeros((), dtype=torch.float64, device=dev)
            for i in rng.permutation(len(steps)):
                v = torch.cat([day(d, ready[d][0]) for d in steps[i]])
                want = torch.cat([ready[d][1] for d in steps[i]])
                loss = ((net(v) - want) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(net.parameters(), 3.0)
                opt.step()
                tot += loss.detach()
            over = tot / len(steps) <= 0.95 or epoch == a.epochs - 1
            if a.h8 and epoch % 6 and not over:                    # printed only, never used to choose: spare the time
                print(f"{q} epoch {epoch} train {tot / len(steps):.4f} {time.time() - t0:.0f} s", flush=True)
                continue
            ic = np.mean([pd.Series(p).corr(pd.Series(lab[d][np.flatnonzero(u[d])].numpy()), method="spearman")
                          for d, p in predict(np.flatnonzero(va)).items()])
            print(f"{q} epoch {epoch} train {tot / len(steps):.4f} val rank IC {ic:.4f} "
                  f"{time.time() - t0:.0f} s", flush=True)
            if over:
                break
        s = np.full(y.shape, np.nan, np.float32)
        for d, p in predict(np.flatnonzero(te)).items():
            s[d, u[d]] = p
        torch.save(net.state_dict(), out / f"{q}.pt")               # the frozen model, for a holdout
        np.save(done, s[te])


if __name__ == "__main__":
    main()
