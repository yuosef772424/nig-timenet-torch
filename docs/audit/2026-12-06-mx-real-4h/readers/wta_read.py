"""Round WTA (PREREGISTERED.md, "Round WTA"), readings 1-3 before the book: the assignment rebuilt on TEST rows as the
payoff term makes it in training (bar 5 raw move, risk-scaled; standardised payoff + 0.5 x the gate's log-probability;
band 10-40 %; 10 % noise when the model has a noise expert), per UTC day; then the gate's accuracy against it (chance =
the largest share), the shares per expert and fold, and what each expert took (coin, volatility tercile, move sign).
Usage: wta_read.py OUT [OUT ...]   (the arm's out folders; every fold_*_seed_* is read)"""
import glob
import sys

import numpy as np
import pandas as pd
import torch
from edge import fwd
from read_r5 import load

from nig_timenet_torch.model.modular.wta import EXPERT_KEY, GATE_KEY, NOISE_KEY, assign_wta

PRIOR, CAP, NOISE, COST = 0.5, (0.10, 0.40), 0.10, 0.0002


def cols(t: pd.DataFrame, key: str) -> np.ndarray:
    c = [x for x in t.columns if x.startswith(key + "_")]
    return t[sorted(c, key=lambda s: int(s.rsplit("_", 1)[1]))].to_numpy()


def read(d: str) -> pd.DataFrame:
    j = load(d)
    t = pd.read_parquet(f"{d}/test_table.parquet").rename(columns={"prediction_made_at": "time", "asset": "coin"})
    t["time"] = pd.to_datetime(t["time"]).dt.tz_localize(None)
    t = j[["time", "coin"]].merge(t, on=["time", "coin"], validate="1:1")
    e = cols(t, EXPERT_KEY)
    k = e.shape[1] // 3
    lg = [e.reshape(-1, k, 3)]
    noise = any(c.startswith(NOISE_KEY) for c in t.columns)
    if noise:
        lg.append(cols(t, NOISE_KEY)[:, None])
    lg = torch.as_tensor(np.concatenate(lg, axis=1))
    gate = torch.as_tensor(cols(t, GATE_KEY))
    r = torch.as_tensor(fwd(j, 5))
    s = np.exp(j["y_close_difficulty"].to_numpy())
    w = torch.as_tensor(np.clip(s.mean() / s, 0.2, 5.0))
    p = torch.softmax(lg, dim=-1)
    pay = (p[..., 0] * (r[:, None] - 2 * COST) + p[..., 1] * (-r[:, None] - 2 * COST)) * w[:, None]
    ok = torch.isfinite(r)
    day = j["time"].dt.floor("D").to_numpy()
    a = np.full(len(j), -1)
    for dd in np.unique(day):
        idx = np.nonzero((day == dd) & ok.numpy())[0]
        if len(idx) < 20:
            continue
        real = pay[idx, :k]
        z = (real - real.mean()) / real.std().clamp_min(1e-12)
        fit = z + PRIOR * torch.log_softmax(gate[idx, :k], dim=-1)
        a[idx] = assign_wta(fit, *CAP, NOISE if noise else 0.0, noise_fit=z).numpy()
    vol = pd.Series(s).groupby(j["time"].to_numpy()).rank(pct=True).to_numpy()
    return pd.DataFrame({"fold": d.rsplit("/", 1)[1].split("_seed_")[0], "seed": d.rsplit("_seed_", 1)[1],
                         "coin": j["coin"].to_numpy(), "a": a, "g": gate.argmax(1).numpy(),
                         "vol": np.digitize(vol, [1 / 3, 2 / 3]), "up": (r.numpy() > 0)})[a >= 0]


def main(*outs: str) -> None:
    f = pd.concat([read(d) for o in outs for d in sorted(glob.glob(f"{o}/fold_*_seed_*"))])
    share = f["a"].value_counts(normalize=True).sort_index()
    print(f"== {len(f)} TEST rows | shares {' '.join(f'{k}:{v:.3f}' for k, v in share.items())} | gate accuracy "
          f"{(f['g'] == f['a']).mean():.3f} against chance {share.max():.3f}")
    print("== gate accuracy and shares per fold")
    for fold, g in f.groupby("fold"):
        sh = g["a"].value_counts(normalize=True).sort_index()
        print(f"  {fold} acc {(g['g'] == g['a']).mean():.3f} chance {sh.max():.3f} | "
              + " ".join(f"{k}:{v:.2f}" for k, v in sh.items()))
    print("== what each expert took: volatility tercile (0 calm .. 2 wild), share of up moves, top coins")
    for e, g in f.groupby("a"):
        vt = g["vol"].value_counts(normalize=True).sort_index()
        coins = g["coin"].value_counts(normalize=True).head(4)
        print(f"  expert {e}: vol {' '.join(f'{k}:{v:.2f}' for k, v in vt.items())} | up {g['up'].mean():.2f} | "
              + " ".join(f"{c} {v:.2f}" for c, v in coins.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
