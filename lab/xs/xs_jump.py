"""Round OWNMSE (docs/audit/2026-12-23-master-dev/PREREGISTERED.md): does MASTER's objective stop our model from
standing against the coins that jump? ``python lab/xs/xs_jump.py ROOT PARENT CHILD MASTER``, once, when the child is
complete. PARENT and CHILD are ``folder:name:seeds``, for example ``runs/direct158-001:direct158:0,1,2``.

The jump part of a book: its gross return over the basket, less the same with every daily move clipped at 20 %."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

CLIP, HALF_WAY, STILL = 0.20, -0.037, -0.050
SPANS = {"2022-24": slice(*R.EARLY), "2024-26": slice(*R.JUDGED), "four years": slice(R.EARLY[0], R.JUDGED[1])}


def ci95(x: np.ndarray, block: int = 5, draws: int = 4000) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    idx = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)
    return tuple(np.quantile(x[idx[:, :n]].mean(axis=1), [0.025, 0.975]))


def jump_part(w: pd.DataFrame, over: pd.DataFrame) -> pd.Series:
    return (w * (over - over.clip(-CLIP, CLIP))).sum(axis=1) * 100


def verdict(change_low: float, late: float) -> str:
    """``change_low``: the lower CI95 of the paired change over four years; ``late``: the child's part on 2024-26."""
    if change_low > 0 and late > HALF_WAY:
        return "SUPPORTED"
    return "REFUTED" if late < STILL else "UNDECIDED"


def main() -> None:
    m = X.load(sys.argv[1])
    uni, sig = X.universe(m), {}
    for k, arg in zip(("PARENT", "CHILD"), sys.argv[2:4], strict=True):
        folder, name, ids = arg.rsplit(":", 2)
        sig[k] = E.mean_rank(E.seeds(Path(folder), uni, name, tuple(map(int, ids.split(",")))))
    sig["MASTER"] = E.mean_rank(E.seeds(Path(sys.argv[4]), uni))
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    w = {k: B.weights(s, m, uni) for k, s in sig.items()}
    part, net = {k: jump_part(v, over) for k, v in w.items()}, {k: B.pnl(v, m)["net"] * 100 for k, v in w.items()}
    for n, s in SPANS.items():
        print(f"\n{n}")
        for k in sig:
            print(f"  {k:7s} jump part {part[k].loc[s].mean():+.3f}  net {net[k].loc[s].mean():+.3f}")
        for what, v in (("jump part", part), ("net", net)):
            d = (v["CHILD"] - v["PARENT"]).loc[s].dropna().to_numpy()
            lo, hi = ci95(d)
            print(f"  CHILD less PARENT, {what}: {d.mean():+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]")
    d = (part["CHILD"] - part["PARENT"]).loc[SPANS["four years"]].dropna().to_numpy()
    print("\nCAUSE:", verdict(ci95(d)[0], part["CHILD"].loc[SPANS["2024-26"]].mean()))


if __name__ == "__main__":
    main()
