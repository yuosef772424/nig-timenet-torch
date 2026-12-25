"""The paper book of ``many_vol`` (docs/audit/2026-12-25-manyvol-paper/PREREGISTERED.md) beside MASTER's: the runner,
the universe, the book, the costs and the ledger are those of ``lab/xs/xs_paper.py``; only the frozen model differs.
No money, no training, no GPU. ``python lab/arch/arch_paper.py ROOT [the options of xs_paper.py]``, from the repository
root. ROOT may be the one MASTER's runner has just filled (then ``--no-fetch``)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "xs")]
import arch_nets as N  # noqa: E402
import xs_paper as P  # noqa: E402

FROZEN = Path(__file__).parent / "frozen_many_vol" / "weights.npz"
SEEDS, LEDGER, START = (20, 21, 22, 23), "docs/paper/many_vol", "2026-12-25"


def given(m: dict, uni: pd.DataFrame, x: np.ndarray, names: list[str], days: np.ndarray,
          frozen: Path) -> list[pd.DataFrame]:
    """What each frozen seed gives on the rows ``days``, as ``arch_train.predict`` makes it: a score, or for an arm of
    ``arch_nets.PROB`` the probability of its side."""
    z = np.load(frozen)
    if list(z["names"]) != names:
        raise SystemExit("the features are not the ones the model was trained on")
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std()
    ok = uni & vol.notna() & (vol > 0)
    lean = vol.where(ok).rank(axis=1, pct=True).to_numpy(np.float32)
    nets = []
    for s in SEEDS:
        net = N.ARMS[str(z["arm"])]()
        net.load_state_dict({k.split("/", 1)[1]: torch.from_numpy(z[k]) for k in z.files if k.startswith(f"s{s}/")})
        nets.append(net.eval())
    out = [np.full(uni.shape, np.nan, np.float32) for _ in SEEDS]
    with torch.no_grad():
        for d in days:
            c = np.flatnonzero(ok.to_numpy()[d])
            if len(c) < 20 or d < N.BACK - 1:
                continue
            w = np.clip((x[d - N.BACK + 1:d + 1][:, c] - z["med"]) / z["mad"], -3, 3)
            w = torch.from_numpy(np.nan_to_num(w).astype(np.float16).astype(np.float32)).transpose(0, 1)
            g, n = torch.zeros(len(c), dtype=torch.long), torch.tensor([float(len(c))])
            b = N.blocks(w, g, n) | {"vol": torch.from_numpy(lean[d, c])}
            for s, net in zip(out, nets, strict=True):
                p = net(b, g, n)
                p = torch.sigmoid(p) if str(z["arm"]) in N.PROB else p
                s[d, c] = (p if p.dim() == 1 else p.mean(1)).numpy()
    return [pd.DataFrame(s, uni.index, uni.columns).where(uni) for s in out]


def signal(m: dict, uni: pd.DataFrame, x: np.ndarray, names: list[str], days: np.ndarray,
           frozen: Path = FROZEN) -> list[pd.DataFrame]:
    """The same as daily percentile ranks."""
    return [s.rank(axis=1, pct=True) for s in given(m, uni, x, names, days, frozen)]


def main() -> None:
    if any(a.startswith("--s") for a in sys.argv[1:]):             # with --no-fetch every day in ROOT is counted
        raise SystemExit(f"the book starts on {START}; earlier days are not for this runner")
    sys.argv += ["--start", START]
    if not any(a.startswith("--l") for a in sys.argv[1:]):
        sys.argv += ["--ledger", LEDGER]
    P.signal = signal
    P.main()


if __name__ == "__main__":
    main()
