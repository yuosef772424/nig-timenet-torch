"""Round ARCH: several arms side by side on one fold's data, on the CPU. ``python lab/arch/arch_train.py ROOT OUT ARMS
SEED QUARTERS [--epochs 24]`` writes OUT/{early,judged}/ARM_sSEED/QUARTER.npy (``xs_ens.py --name ARM`` reads them);
finished ones are skipped. The training is LONGTRAIN's: AdamW 1e-4 with weight decay 0.01, batches of whole days of
about 1024 rows, cosine rate, clip 1, weight average 0.999, MASTER's objective (``xs_loss.day_mse``), last weights."""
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
    def __init__(self, root: str, q: pd.Period):
        f = Path(root) / "arch"
        m = np.load(f / "meta.npz")
        self.days, self.ok, self.path = pd.DatetimeIndex(m["days"]), m["ok"], m["path"]
        _, self.tr, self.va, self.te = next(k for k in R.folds(self.days) if k[0] == q)
        self.full = m["full"]
        self.z = torch.from_numpy(np.load(f / f"{q}.npy", mmap_mode="c"))
        self.y = torch.from_numpy(self.path[..., -1])

    def batch(self, days, mask: np.ndarray):
        """The rows of whole days: the four blocks, the day group, its size, the label."""
        xs, gs, ys, ns = [], [], [], []
        for i, d in enumerate(days):
            c = torch.from_numpy(np.flatnonzero(mask[d]))
            xs.append(self.z[d - N.BACK + 1:d + 1].index_select(1, c).transpose(0, 1))
            gs.append(torch.full((len(c),), i))
            ys.append(self.y[d, c])
            ns.append(len(c))
        g, n = torch.cat(gs), torch.tensor(ns, dtype=torch.float32)
        return N.blocks(torch.cat(xs).float(), g, n), g, n, torch.cat(ys)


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
    gg = (g[:, None] + torch.arange(k) * (int(g.max()) + 1)).T.reshape(-1)
    return xs_loss.day_mse(p.T.reshape(-1), y.repeat(k), gg)


def train(data: Data, arms: list[str], seed: int, epochs: int) -> tuple[dict, dict]:
    nets, ema, opts, ics = {}, {}, {}, {a: [] for a in arms}
    for a in arms:
        torch.manual_seed(seed)
        nets[a] = N.ARMS[a]()
        ema[a] = {k: v.detach().clone() for k, v in nets[a].state_dict().items()}
        opts[a] = torch.optim.AdamW(nets[a].parameters(), 1e-4, weight_decay=0.01)
    days = np.flatnonzero(data.tr & (data.full.sum(1) >= 5))
    size, rng = data.full.sum(1), np.random.default_rng(seed)
    plan = [day_batches(days, size, rng) for _ in range(epochs)]
    total, step, spent = sum(map(len, plan)), 0, dict.fromkeys(arms, 0.0)
    for ep, batches in enumerate(plan):
        for days_ in batches:
            b, g, n, y = data.batch(days_, data.full)
            step += 1
            lr = 0.5e-4 * (1 + math.cos(math.pi * (step - 1) / total))
            d = min(0.999, (1 + step) / (10 + step))
            for a in arms:
                t = time.time()
                opts[a].param_groups[0]["lr"] = lr
                opts[a].zero_grad()
                loss_of(nets[a](b, g, n), y, g).backward()
                torch.nn.utils.clip_grad_norm_(nets[a].parameters(), 1.0)
                opts[a].step()
                with torch.no_grad():
                    for k, v in nets[a].state_dict().items():
                        ema[a][k].lerp_(v, 1 - d)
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
    return grids, {a: {"val_ic": ics[a], "s": round(spent[a]), "steps": total} for a in arms}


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
                out[a][int(d)] = (p if p.dim() == 1 else p.mean(1)).numpy()
                net.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("arms")
    ap.add_argument("seed", type=int)
    ap.add_argument("quarters", help="a comma list, for example 2022Q3,2022Q4")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    first = pd.Period(R.JUDGED[0], "Q")
    for q in (pd.Period(k, "Q") for k in a.quarters.split(",")):
        where = {k: a.out / ("early" if q < first else "judged") / f"{k}_s{a.seed}" for k in a.arms.split(",")}
        todo = [k for k, w in where.items() if not (w / f"{q}.npy").exists()]
        if not todo:
            continue
        grids, info = train(Data(a.root, q), todo, a.seed, a.epochs)
        for k in todo:
            where[k].mkdir(parents=True, exist_ok=True)
            (where[k] / f"{q}.json").write_text(json.dumps(info[k]), encoding="utf-8")
            np.save(where[k] / f"{q}.npy", grids[k])
            print(time.strftime("%T"), q, k, a.seed, json.dumps(info[k]), flush=True)


if __name__ == "__main__":
    main()
