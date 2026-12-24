"""The model itself: do the saved weights give the saved scores, does any input see the future, what does it use?
``python check_model.py ROOT RUNS`` (CPU; the features of all coins need about 10 GB)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "lab/xs")
import xs_data as X  # noqa: E402
import xs_dev  # noqa: E402
import xs_h8 as H  # noqa: E402
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402

QUARTERS = {"early": ("2022Q3", "2023Q4"), "judged": ("2024Q4", "2026Q2")}


def no_future(root: str) -> None:
    m4 = H.bars(root)
    m, uni = H.grid(m4, root)
    full = X.universe(X.load(root))
    coins = [c for c in uni.columns if uni[c].any()][::6]
    for t in ("2023-03-07 08:00", "2025-02-11 16:00", "2026-05-20 00:00"):
        t = pd.Timestamp(t)
        a = X.alpha158({k: v.loc[t - pd.Timedelta("40D"):, coins] for k, v in m4.items()})
        b = X.alpha158({k: v.loc[t - pd.Timedelta("40D"):t, coins] for k, v in m4.items()})
        worst = max(np.nanmax(np.abs(a[k].loc[t].to_numpy(float) - b[k].loc[t].to_numpy(float)), initial=0) for k in a)
        same = all((a[k].loc[t].isna() == b[k].loc[t].isna()).all() for k in a)
        d = t.floor("D")
        day = {k: v.loc[:d] for k, v in X.load(root).items()}
        cut = {k: v.loc[:t] for k, v in m.items()}
        mk = np.abs(M.market(m, uni)[m["c"].index.get_loc(t)] - M.market(cut, uni.loc[:t])[-1])
        print(f"data ended at {t}: largest change of {len(a)} features x {len(coins)} coins {worst:.1e}, same gaps {same}, "
              f"63 market inputs {np.nanmax(mk):.1e}, universe unchanged {bool((X.universe(day).loc[d] == full.loc[d]).all())}", flush=True)


def main() -> None:
    root, runs = sys.argv[1], Path(sys.argv[2])
    torch.set_num_threads(8)
    no_future(root)
    xs_official.fetch("master", root)
    xs_dev.install("nocoins")
    from master import MASTER
    m, uni, names, x, y = H.cached(root)
    mk, u = M.market(m, uni), uni.to_numpy()
    kind = {"candle shape": [n for n in names if n.startswith("K") or n in ("OPEN0", "HIGH0", "LOW0", "VWAP0")],
            "volume": [n for n in names if n.startswith(("V", "W", "CORR", "CORD")) and n != "VWAP0"]}
    kind["price, 5 to 10 candles"] = [n for n in names if n not in sum(kind.values(), []) and n.rstrip("0123456789") != n and int(n[len(n.rstrip("0123456789")):]) <= 10]
    kind["price, 20 to 60 candles"] = [n for n in names if n not in sum(kind.values(), [])]
    print({k: len(v) for k, v in kind.items()}, flush=True)
    drop = {}
    for q, tr, va, te in R.folds(y.index):
        span = next((s for s, v in QUARTERS.items() if str(q) in v), None)
        if not span:
            continue
        i = y.index
        print(f"\n{q}: training {i[tr][0]} .. {i[tr][-1]} (the last label ends 8 h later), test from {i[te][0]}")
        rows = slice(0, int(np.flatnonzero(te)[-1]) + 1)
        fit = np.flatnonzero(tr[rows])
        first = np.flatnonzero(te)[0] - M.BACK
        scale = np.concatenate([fit, np.arange(first, rows.stop)])  # the fit uses every 7th training row, as in training
        z = R.robust_z(np.asarray(x[scale]), np.arange(len(scale)) < len(fit), None, np.float16)[len(fit):]
        zm = R.robust_z(mk[rows, None].astype(np.float32), tr[rows])[first:, 0]
        net = xs_dev_net(MASTER)
        net.load_state_dict(torch.load(runs / span / "master_s2" / f"{q}.pt", map_location="cpu"))
        net.eval()
        saved = np.load(runs / span / "master_s2" / f"{q}.npy")
        days = [d for d in np.flatnonzero(te) if u[d].sum() >= 20]

        def score(shuffle: list[int] | None = None, gate: bool = False, z=z, zm=zm, net=net, first=first, days=days) -> list[np.ndarray]:
            rng, out = np.random.default_rng(0), []
            with torch.no_grad():
                for d in days:
                    c = np.flatnonzero(u[d])
                    v = torch.from_numpy(z[d - first - M.BACK + 1:d - first + 1][:, c]).transpose(0, 1).float()
                    if shuffle is not None:
                        v[:, :, shuffle] = v[torch.from_numpy(rng.permutation(len(c)))][:, :, shuffle]
                    g = torch.from_numpy(zm[d - first - M.BACK + 1:d - first + 1]).float()
                    out.append(net(torch.cat([v, (g * 0 if gate else g).expand(len(v), -1, -1)], dim=2)).numpy())
            return out

        def ic(s: list[np.ndarray], days=days) -> float:
            return float(np.nanmean([pd.Series(p).corr(pd.Series(y.to_numpy()[d, u[d]]), method="spearman") for d, p in zip(days, s, strict=True)]))

        base, t0 = score(), np.flatnonzero(te)[0]
        old = [saved[d - t0][u[d]] for d in days]
        print("  scores again against saved: largest gap %.1e of a spread of %.1e, smallest rank correlation %.6f" % (
            max(np.abs(a - b).max() for a, b in zip(base, old, strict=True)), np.mean([b.std() for b in old]),
            min(pd.Series(a).corr(pd.Series(b), method="spearman") for a, b in zip(base, old, strict=True))), flush=True)
        r = {"all inputs": ic(base), **{f"without {k}": ic(score([names.index(n) for n in v])) for k, v in kind.items()}, "without the market gate": ic(score(gate=True))}
        drop[str(q)] = r
        print("  rank IC", {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("\nmean of the four quarters\n" + pd.DataFrame(drop).mean(axis=1).round(4).to_string())


def xs_dev_net(cls):
    return cls(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, gate_input_start_index=158, gate_input_end_index=221, beta=5)


if __name__ == "__main__":
    main()
