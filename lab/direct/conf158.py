"""CONF158 (docs/audit/2026-12-24-conf158/PREREGISTERED.md): is our model's confidence a filter for its trades?
``conf158.py heads ROOT WEIGHTS SCORES OUT.npz``: the uncertainty heads of the saved nets of LONGTRAIN on
their test quarters; stops if the scores are not the saved ones. ``... read ROOT SCORES OUT.npz``: the reading."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

HEADS, NAME = ("confidence", "epistemic", "aleatoric"), "direct158mse"
SPANS = {"2022-24": slice(*R.EARLY), "2024-26": slice(*R.JUDGED), "four years": slice(R.EARLY[0], R.JUDGED[1])}


def heads(root: str, weights: Path, scores: Path, out: Path, seeds: tuple = (0, 1, 2)) -> None:
    import torch
    import wide158 as P
    import wide_direct as W

    from nig_timenet_torch.model.architectures import ModelSettings
    from nig_timenet_torch.workflow import flat_run
    pan, first = P.Panel158(root, "cpu"), pd.Period(R.JUDGED[0], "Q")
    got = {f"{h}_{s}": np.full(pan.u.shape, np.nan, np.float32) for h in HEADS for s in seeds}
    for q, tr, _, te in R.folds(pan.index):
        part = out.parent / f"{out.stem}_{q}.npz"                  # a lost machine loses one quarter, not all
        if part.exists():
            for k, v in np.load(part).items():
                got[k][te] = v
            continue
        span = "early" if q < first else "judged"
        pan.fold(tr)
        d, c = pan.rows(te, False)
        x, day = pan.inputs(d, c), np.split(np.arange(len(d)), np.flatnonzero(np.diff(d)) + 1)
        for s in seeds:
            rs = W.settings(2, s, "cpu", 24)
            net = flat_run.make_trainer(rs, ModelSettings("modular", rs.model.overrides), W.TARGETS, W.BARS, x.shape[2],
                                        torch.device("cpu")).model
            net.load_state_dict(torch.load(weights / span / f"{NAME}_s{s}" / f"{q}.pt", map_location="cpu"))
            net.eval()
            with torch.no_grad():
                o = [net(x[k[0]:k[-1] + 1]) for k in day]
            p = W._grid(pan, np.concatenate([v["y_close"].reshape(-1).numpy() for v in o]), d, c)[te]
            old = np.load(scores / span / f"{NAME}_s{s}" / f"{q}.npy")
            far = float(np.nanmax(np.abs(p - old)) / np.nanstd(old))
            print(q, s, f"largest gap to the saved score {far:.1e} sd", flush=True)
            if far > 1e-2 or not np.array_equal(np.isnan(p), np.isnan(old)):
                raise SystemExit("not the saved scores")
            for h in HEADS:
                got[f"{h}_{s}"][d, c] = np.concatenate([v[f"y_close_{h}"].reshape(-1).numpy() for v in o])
        np.savez_compressed(part, **{k: v[te] for k, v in got.items()})
    np.savez_compressed(out, **got)


def halves(sig: pd.DataFrame, sure: pd.DataFrame, share: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The score with only the surer (the less sure) half of the best and of the worst ``share`` left at the ends:
    a book of ``share / 2`` a side then holds exactly those."""
    s, m, out = sig.to_numpy(), sure.to_numpy(), []
    for side in (1, -1):
        a = np.full(s.shape, np.nan)
        for d in range(len(s)):
            ok = np.flatnonzero(np.isfinite(s[d]) & np.isfinite(m[d]))
            k = int(round(len(ok) * share / 2))
            order = ok[np.argsort(s[d, ok], kind="stable")]
            a[d, ok] = 0.0
            for sign, ends in ((-1, order[:2 * k]), (1, order[len(order) - 2 * k:])):
                keep = ends[np.argsort(-side * m[d, ends], kind="stable")][:k]
                a[d, keep] = sign
        out.append(pd.DataFrame(a, sig.index, sig.columns))
    return out[0], out[1]


def interval(x: np.ndarray, level: float, block: int = 5, draws: int = 4000) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    return tuple(np.quantile(x[i[:, :n]].mean(axis=1), [(1 - level) / 2, (1 + level) / 2]))


def read(root: str, scores: Path, file: Path) -> None:
    m = X.load(root)
    uni = X.universe(m)
    y, four = X.label(m, uni), SPANS["four years"]
    six = E.seeds(scores, uni, NAME, (0, 1, 2, 3, 4, 5))
    sig, z = E.mean_rank(six[:3]), np.load(file)
    ok = sig.notna()

    def rank(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, uni.index, uni.columns).where(ok).rank(axis=1, pct=True)

    sure = {h: sum(rank(z[f"{h}_{s}"] * (1 if h == "confidence" else -1)) for s in range(3)) / 3 for h in HEADS}
    sure["agreement"] = rank(-np.std(np.stack([s.to_numpy() for s in six]), axis=0))

    def net(s: pd.DataFrame, share: float = 0.1) -> pd.Series:
        return B.pnl(B.weights(s, m, uni, share=share), m)["net"].loc[four] * 100

    base, wide = net(sig), net(sig, 0.2)

    def show(name: str, n: pd.Series) -> None:
        v = E.line(n / 100)
        print(f"{name:18s}" + "".join(f" {k} {n.loc[s].mean():+.4f}" for k, s in SPANS.items())
              + f"  Sharpe {v['sr_year']:.2f}  max DD {v['maxdd']:.1f}  quarters {v['q']}", flush=True)

    show("BASE", base)
    show("WIDE", wide)
    ret, vol = y.where(ok), np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(ok)
    want = sig.sub(sig.mean(axis=1), axis=0).div(sig.std(axis=1), axis=0)
    got = ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)
    miss, end = (got - want).abs(), sig.rank(axis=1, pct=True)
    side = (end > 0.9).astype(float) - (end <= 0.1)
    gain = (got * side).where(side != 0)
    rel = ret.sub(ret.mean(axis=1), axis=0) * side.where(side != 0) * 100
    verdict = []
    for h, s in sure.items():
        a, b = (net(k) for k in halves(sig, s))
        print()
        show(f"{h}: SURE", a)
        show(f"{h}: UNSURE", b)
        for n, d in (("SURE less BASE", a - base), ("SURE less WIDE", a - wide), ("SURE less UNSURE", a - b)):
            lo, hi = interval(d.dropna().to_numpy(), 0.9875)
            print(f"  {n:17s} {d.mean():+.4f} CI98.75 [{lo:+.4f}, {hi:+.4f}]"
                  + "".join(f"  {k} {d.loc[p].mean():+.4f}" for k, p in list(SPANS.items())[:2]))
            if n == "SURE less BASE":
                verdict.append((lo > 0, min(d.mean(), *(d.loc[p].mean() for p in list(SPANS.values())[:2])) > 0))
        third = s.where(gain.notna()).rank(axis=1, pct=True)
        for n, k in (("least sure", third <= 1 / 3), ("middle", (third > 1 / 3) & (third <= 2 / 3)),
                     ("most sure", third > 2 / 3)):
            g = rel.where(k).loc[four].stack().dropna()
            print(f"  positions, {n:10s} n {len(g)}  right {100 * (g > 0).mean():.1f} %  win / loss "
                  f"{g[g > 0].mean() / -g[g < 0].mean():.3f}  mean 5-day gain over the basket {g.mean():+.3f} %")
        rk = s.where(ok).rank(axis=1, pct=True)
        ics = [B.rank_ic(sig.where((rk > lo) & (rk <= lo + 1 / 3)), y).loc[four].mean() for lo in (0, 1 / 3, 2 / 3)]
        print("  rank IC of the score by third of sureness", np.round(ics, 4),
              " sureness with the size of the error", round(B.rank_ic(s, miss).loc[four].mean(), 3),
              " with volatility", round(B.rank_ic(s, vol).loc[four].mean(), 3), flush=True)
    if any(a and b for a, b in verdict):
        print("\nVERDICT: A FILTER")
    else:
        print("\nVERDICT:", "UNDECIDED" if any(b for _, b in verdict) else "NOT A FILTER")


if __name__ == "__main__":
    if sys.argv[1] == "heads":
        heads(sys.argv[2], *map(Path, sys.argv[3:6]))
    else:
        read(sys.argv[2], *map(Path, sys.argv[3:5]))
