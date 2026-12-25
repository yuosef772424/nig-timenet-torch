"""Round ARCH: several arms side by side on one fold's data, on the card if there is one.
``python lab/arch/arch_train.py ROOT OUT ARMS SEEDS QUARTERS [--epochs 24]`` writes
OUT/{early,judged}/ARM_sSEED/QUARTER.npy (``xs_ens.py --name ARM`` reads them); finished ones are skipped. The training
is LONGTRAIN's: AdamW 1e-4 with weight decay 0.01, batches of whole days of about 1024 rows, cosine rate, clip 1, weight
average 0.999, MASTER's objective (``xs_loss.day_mse``), last weights."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "xs")]
import arch_nets as N  # noqa: E402
import xs_loss  # noqa: E402
import xs_run as R  # noqa: E402


class Data:
    def __init__(self, root: str, q: pd.Period, dev: str = "cpu"):
        self.dev = dev
        f = Path(root) / "arch"
        m = np.load(f / "meta.npz")
        self.days, self.ok, self.path = pd.DatetimeIndex(m["days"]), m["ok"], m["path"]
        _, self.tr, self.va, self.te = next(k for k in R.folds(self.days) if k[0] == q)
        self.full = m["full"]
        self.z = torch.from_numpy(np.load(f / f"{q}.npy", mmap_mode="c")).to(dev)
        self.y = torch.from_numpy(self.path[..., -1]).to(dev)
        move = pd.DataFrame(np.where(self.full, self.path[..., -1], np.nan))
        mean = pd.DataFrame(np.where(self.full, self.path.mean(axis=2), np.nan))     # of the five prices
        side = {"win": move.gt(move.median(axis=1), axis=0), "up": move > 0,
                "win_mean": mean.gt(mean.median(axis=1), axis=0), "mean": mean,
                "next": pd.DataFrame(self.path[..., 0])}
        self.side = {k: torch.from_numpy(v.to_numpy(np.float32).copy()).to(dev) for k, v in side.items()}
        vol = pd.DataFrame(np.where(self.ok, m["vol"], np.nan))    # the 60-day volatility, as its rank of the day
        self.vol = torch.from_numpy(vol.rank(axis=1, pct=True).to_numpy(np.float32)).to(dev)

    def batch(self, days, mask: np.ndarray):
        """The rows of whole days: the four blocks, the day group, its size, the label."""
        coins = [np.flatnonzero(mask[d]) for d in days]
        size = np.array([len(c) for c in coins])
        at = np.stack([np.repeat(np.arange(len(days)), size), np.repeat(np.asarray(days), size), np.concatenate(coins)])
        g, d, c = torch.from_numpy(at).to(self.dev)
        n = torch.from_numpy(size).to(self.dev, torch.float32)
        x = self.z[d[:, None] - torch.arange(N.BACK - 1, -1, -1, device=self.dev), c[:, None]].float()
        side = {k: v[d, c] for k, v in self.side.items()}
        return N.blocks(x, g, n) | {"vol": self.vol[d, c]} | side, g, n, self.y[d, c]


def day_batches(days: np.ndarray, size: np.ndarray, rng, rows: int = 1024) -> list[list[int]]:
    out, cur, k = [], [], 0
    for d in rng.permutation(days):
        if cur and k + size[d] > rows:
            out.append(cur)
            cur, k = [], 0
        cur.append(int(d))
        k += size[d]
    return [*out, cur]


def loss_of(p: torch.Tensor, y: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    if p.dim() == 1:
        return xs_loss.day_mse(p, y, g)
    k = p.shape[1]                                                 # one loss a member: its days are groups of their own
    gg = (g[:, None] + torch.arange(k, device=g.device) * (g.max() + 1)).T.reshape(-1)
    return xs_loss.day_mse(p.T.reshape(-1), y.repeat(k), gg)


def side_loss(p: torch.Tensor, up: torch.Tensor, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """The cross entropy of the members' logits with the side, every day of the same weight."""
    e = torch.nn.functional.binary_cross_entropy_with_logits(p, up[:, None].expand_as(p), reduction="none")
    return N.day_mean(e, g, n).mean()


def train(data: Data, arms: list[str], seed: int, epochs: int) -> tuple[dict, dict, dict]:
    """The scores of the test days, the notes and the averaged weights of each arm."""
    nets, ema, opts, ics = {}, {}, {}, {a: [] for a in arms}
    for a in arms:
        torch.manual_seed(seed)
        nets[a] = N.ARMS[a]().to(data.dev)
        ema[a] = {k: v.detach().clone() for k, v in nets[a].state_dict().items()}
        opts[a] = torch.optim.AdamW(nets[a].parameters(), N.LR.get(a, 1e-4), weight_decay=0.01)
    live = {a: list(nets[a].parameters()) for a in arms}           # no buffers in these nets
    kept = {a: [ema[a][k] for k, _ in nets[a].named_parameters()] for a in arms}
    days = np.flatnonzero(data.tr & (data.full.sum(1) >= 5))
    size, rng = data.full.sum(1), np.random.default_rng(seed)
    plan = [day_batches(days, size, rng) for _ in range(epochs)]
    total, step, spent = sum(map(len, plan)), 0, dict.fromkeys(arms, 0.0)
    for ep, batches in enumerate(plan):
        for days_ in batches:
            b, g, n, y = data.batch(days_, data.full)
            step += 1
            part = 0.5 * (1 + math.cos(math.pi * (step - 1) / total))
            d = min(0.999, (1 + step) / (10 + step))
            for a in arms:
                t = time.time()
                opts[a].param_groups[0]["lr"] = N.LR.get(a, 1e-4) * part
                opts[a].zero_grad()
                p = nets[a](b, g, n)
                (side_loss(p, b[N.PROB[a]], g, n) if a in N.PROB else
                 loss_of(p, b[N.TARGET[a]] if a in N.TARGET else y, g)).backward()
                torch.nn.utils.clip_grad_norm_(nets[a].parameters(), 1.0)
                opts[a].step()
                with torch.no_grad():
                    torch._foreach_lerp_(kept[a], live[a], 1 - d)
                spent[a] += time.time() - t
        if ep in (0, 3, 7, 15, epochs - 1):                        # printed only, chooses nothing
            for a, p in predict(data, nets, ema, np.flatnonzero(data.va)[::5]).items():
                ics[a].append(round(float(np.nanmean([pd.Series(v).corr(data_y(data, d), method="spearman")
                                                     for d, v in p.items()])), 4))
    test = predict(data, nets, ema, np.flatnonzero(data.te))
    grids = {}
    for a, p in test.items():
        s = np.full(data.ok.shape, np.nan, np.float32)
        for d, v in p.items():
            s[d, data.ok[d]] = v
        grids[a] = s[data.te]
    return grids, {a: {"val_ic": ics[a], "s": round(spent[a]), "steps": total} for a in arms}, ema


def data_y(data: Data, d: int) -> pd.Series:
    return pd.Series(data.path[d, data.ok[d], -1])


def predict(data: Data, nets: dict, ema: dict, days: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    out = {a: {} for a in nets}
    with torch.no_grad():
        for d in days:
            if data.ok[d].sum() < 5:
                continue
            b, g, n, _ = data.batch([d], data.ok)
            for a, net in nets.items():
                net.eval()
                p = torch.func.functional_call(net, ema[a], (b, g, n))
                p = torch.sigmoid(p) if a in N.PROB else p
                out[a][int(d)] = (p if p.dim() == 1 else p.mean(1)).cpu().numpy()
                net.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("arms")
    ap.add_argument("seeds", help="a comma list")
    ap.add_argument("quarters", help="E (2022Q3 to 2024Q2), J (the eight after) or a comma list")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    first, spans = pd.Period(R.JUDGED[0], "Q"), {"E": R.EARLY, "J": R.JUDGED}
    qs = pd.period_range(*spans[a.quarters], freq="Q") if a.quarters in spans else map(pd.Period, a.quarters.split(","))
    for q in qs:
        data = None                                                # one fold on the card at a time
        for seed in map(int, a.seeds.split(",")):
            where = {k: a.out / ("early" if q < first else "judged") / f"{k}_s{seed}" for k in a.arms.split(",")}
            todo = [k for k, w in where.items() if not (w / f"{q}.npy").exists()]
            if not todo:
                continue
            data = data or Data(a.root, q, dev)
            grids, info, _ = train(data, todo, seed, a.epochs)
            for k in todo:
                where[k].mkdir(parents=True, exist_ok=True)
                (where[k] / f"{q}.json").write_text(json.dumps(info[k]), encoding="utf-8")
                np.save(where[k] / f"{q}.npy", grids[k])
                print(time.strftime("%T"), q, k, seed, json.dumps(info[k]), flush=True)


if __name__ == "__main__":
    main()
