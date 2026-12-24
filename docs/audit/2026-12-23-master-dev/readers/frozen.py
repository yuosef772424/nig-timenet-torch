"""Interventions on the FROZEN weights of MASTERENS (information): ``python frozen.py ROOT RUNSMASTER OUT.npz`` from the
repository root, on a GPU. One change at a time in the forward pass, the mean of the daily percentile ranks of seeds 2
to 5 for each; ``base`` must equal the saved scores. Unsealed coins, days before 2026-07-01. A frozen intervention shows
what the trained net relies on, not what a net trained without the part would lack."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "lab/xs")
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402

SEEDS, F0 = (2, 3, 4, 5), 158
GATE = ("gate_mean", "gate_other_day", "gate_flat")
COIN = ("self", "uniform", "wrong_coins", "other_day", "no_coins")
TIME = ("shuffle_8", "shuffle_first_7", "last_day_only")
KINDS = ("base", *GATE, *COIN, *TIME, "gate_mean+self")


def attention(s, x, kind: str, rng: torch.Generator, other=None):
    """The official SAttention in eval mode, with who is listened to changed."""
    x = s.norm1(x)
    src = x if other is None else s.norm1(other)
    q, k, v = s.qtrans(x).transpose(0, 1), s.ktrans(src).transpose(0, 1), s.vtrans(src).transpose(0, 1)
    out, dim = [], s.d_model // s.nhead
    for i in range(s.nhead):
        a, b, c = (t[:, :, i * dim:(i + 1) * dim] for t in (q, k, v))
        w = torch.softmax(a @ b.transpose(1, 2) / s.temperature, -1)
        if kind == "self":
            w = torch.eye(w.shape[-1], device=w.device).expand_as(w)
        elif kind == "uniform":
            w = torch.full_like(w, 1 / w.shape[-1])
        elif kind == "wrong_coins":                                # the same weights, given to other coins
            w = w[:, :, torch.randperm(w.shape[-1], generator=rng, device=w.device)]
        elif kind == "no_coins":
            w = torch.zeros_like(w)
        out.append((w @ c).transpose(0, 1))
    y = s.norm2(x + torch.cat(out, -1))
    return y + s.ffn(y)


def forward(net, z, kind: str, rng: torch.Generator, gate_in: dict, other=None):
    src, g = z[:, :, :F0], net.feature_gate(z[:, -1, F0:F0 + 63])
    for part in kind.split("+"):
        if part in ("gate_mean", "gate_other_day"):
            g = net.feature_gate(gate_in[part][None]).expand(len(z), -1)
        elif part == "gate_flat":
            g = torch.ones_like(g)
        elif part == "shuffle_8":
            src = src[:, torch.randperm(M.BACK, generator=rng, device=z.device)]
        elif part == "shuffle_first_7":
            src = src[:, torch.cat([torch.randperm(M.BACK - 1, generator=rng, device=z.device),
                                    torch.tensor([M.BACK - 1], device=z.device)])]
        elif part == "last_day_only":
            src = src[:, -1:].expand(-1, M.BACK, -1)
    embed, pos, tatt, satt, last, head = net.layers
    h = tatt(pos(embed(src * g[:, None])))
    o = None
    if other is not None:
        go = net.feature_gate(other[:, -1, F0:F0 + 63])
        o = tatt(pos(embed(other[:, :, :F0] * go[:, None])))
    coin = next((p for p in kind.split("+") if p in COIN), "base")
    return head(last(attention(satt, h, coin, rng, o))).squeeze(-1)


def main() -> None:
    root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    xs_official.fetch("master", root)
    from master import MASTER
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, uni, _, x, y = R.prepare(root, Path("."))
    x = np.concatenate([x, np.repeat(M.market(m, uni)[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
    x[~np.isfinite(x)] = np.nan
    u, first = uni.to_numpy(), pd.Period(R.JUDGED[0], "Q")
    score = {k: np.zeros(u.shape, np.float32) for k in KINDS}
    for q, tr, _, te in R.folds(y.index):
        z = torch.from_numpy(R.robust_z(x, tr)).to(dev)
        fit = np.flatnonzero(tr & (u.sum(axis=1) >= 40))
        coin = [int(np.flatnonzero(u[d])[0]) for d in fit]         # the market columns are the same for every coin
        gate_mean = z[fit, coin, F0:].mean(0)
        days = np.flatnonzero(te)
        for s in SEEDS:
            folder = runs / ("early" if q < first else "judged") / f"master_s{s}"
            net = MASTER(F0, 256, 4, 2, 0.5, 0.5, F0, F0 + 63, 5).to(dev)
            net.load_state_dict(torch.load(folder / f"{q}.pt", map_location=dev))
            net.eval()
            saved, pick = np.load(folder / f"{q}.npy"), np.random.default_rng(s)
            rng = torch.Generator(dev).manual_seed(s)
            stats, same = [], []
            with torch.no_grad():
                for i, d in enumerate(days):
                    c = np.flatnonzero(u[d])
                    v = z[d - M.BACK + 1:d + 1][:, c].transpose(0, 1)
                    e = int(pick.choice(days[np.abs(days - d) > M.BACK]))
                    other = z[e - M.BACK + 1:e + 1][:, np.flatnonzero(u[e])].transpose(0, 1)
                    k = int(pick.integers(len(fit)))
                    gates = {"gate_mean": gate_mean, "gate_other_day": z[fit[k], coin[k], F0:]}
                    for kind in KINDS:
                        p = forward(net, v, kind, rng, gates, other if kind == "other_day" else None).cpu().numpy()
                        score[kind][d, c] += (pd.Series(p).rank(pct=True) / len(SEEDS)).to_numpy()
                        if kind == "base":
                            same.append(float(np.abs(p - saved[i, c]).max()))
                    embed, pos, tatt, satt, _, _ = net.layers
                    g = net.feature_gate(v[:1, -1, F0:F0 + 63])
                    h = satt.norm1(tatt(pos(embed(v[:, :, :F0] * g[:, None]))))
                    a, b = satt.qtrans(h)[:, -1, :128], satt.ktrans(h)[:, -1, :128]
                    w = torch.softmax(a @ b.T / satt.temperature, -1)
                    stats.append([float(1 / (w ** 2).sum(1).mean()) / len(c), float(w.diagonal().mean()) * len(c),
                                  float(g.max()), float(g.min())])
            print(q, s, "largest gap to the saved scores", f"{max(same):.1e}", "| coins listened to (share of a day), "
                  "own weight x coins, gate max, min", np.round(np.mean(stats, axis=0), 3), flush=True)
        del z
        np.savez_compressed(out, uni=np.packbits(u),
                            **{k: np.round(v[u] * 6e4).astype(np.uint16) for k, v in score.items()})


if __name__ == "__main__":
    main()
