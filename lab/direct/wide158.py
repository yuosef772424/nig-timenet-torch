"""Round DIRECT158 (docs/audit/2026-12-23-direct158/PREREGISTERED.md): the model of Round DIRECTW on MASTER's inputs,
Qlib's 158 features over 8 days, scaled as for MASTER. Everything else is ``wide_direct.py``.

``python lab/direct/wide158.py ROOT OUT --seeds 0 [--spans early,judged]``   (resumes finished quarters)
``... --plant L|N --strength 0.05``: known-answer run on one quarter. ``--loss day_mse``: MASTER's objective in place of
this model's own (``lab/xs/xs_loss.py``), saved as ``direct158mse_s*``. ``--loss abs_none|abs_real|abs_own``: Round
ABSRANK, the coin's own move with a rank weight, saved as ``direct158absnone_s*`` and so on."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
sys.path.insert(0, str(Path(__file__).parent))
import wide_direct as W  # noqa: E402
import xs_data as X  # noqa: E402
import xs_loss  # noqa: E402
import xs_run as R  # noqa: E402

W.BARS = 8                                                         # xs_master.BACK
PLANT_L, PLANT_BAR = "VSUMD30", ("KMID", 3)                        # the planted signals: features the model is given


class Panel158(W.Panel):
    """The labels and rows of DIRECTW, the inputs of MASTER: ``fold`` scales them on the fold's training days."""

    def __init__(self, root: str, dev: str, plant: str = "", strength: float = 0.0):
        super().__init__(root, dev)
        f = X.alpha158(X.load(root))
        self.names = list(f)
        self.raw = np.stack([v.to_numpy(np.float32) for v in f.values()], axis=2)
        self.raw[~np.isfinite(self.raw)] = np.nan
        self.signal = self._plant(plant) if plant else None
        if plant:
            d = strength * self.vol * X.HOLD ** 0.5 * self.signal
            self.path = self.path + d[..., None] * np.arange(1, X.HOLD + 1) / X.HOLD

    def _plant(self, kind: str) -> np.ndarray:
        """L: one feature three days back (linear). N: its sign times today's KMID (no linear part)."""
        one = np.roll(self.raw[..., self.names.index(PLANT_L)], PLANT_BAR[1], axis=0)
        back = W.xs_z(np.nan_to_num(one), self.u)
        if kind == "L":
            return back
        body = np.nan_to_num(self.raw[..., self.names.index(PLANT_BAR[0])])
        return W.xs_z(np.sign(back) * W.xs_z(body, self.u), self.u)

    def fold(self, tr: np.ndarray) -> None:
        self.x = None                                              # free the card before the next fold
        self.x = torch.from_numpy(R.robust_z(self.raw, tr)).to(self.dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--spans", default="early,judged")
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--plant", default="", choices=["", "L", "N"])
    ap.add_argument("--strength", type=float, default=0.05)
    ap.add_argument("--loss", default="own", choices=["own", *xs_loss.USE])
    ap.add_argument("--last", action="store_true", help="keep the last epoch, no choice by the validation days")
    a = ap.parse_args()
    pan = Panel158(a.root, "cuda" if torch.cuda.is_available() else "cpu", a.plant, a.strength)
    first = pd.Period(R.JUDGED[0], "Q")
    name = {"own": "direct158", "day_mse": "direct158mse"}.get(a.loss, "direct158" + a.loss.replace("_", ""))
    change = xs_loss.USE.get(a.loss)
    for seed in map(int, a.seeds.split(",")):
        for span in a.spans.split(","):
            out = a.out / span / (f"{name}_s{seed}" + (f"_{a.plant}{a.strength}" if a.plant else ""))
            out.mkdir(parents=True, exist_ok=True)
            folds = [f for f in R.folds(pan.index) if (f[0] < first) == (span == "early")]
            for q, tr, va, te in folds[:a.quarters]:
                if (out / f"{q}.npy").exists():
                    continue
                pan.fold(tr)
                s, info = W.fit_net(pan, q, tr, va, te, a.depth, seed, a.epochs, out / f"{q}.pt", change, a.last)
                if a.plant:
                    k = np.isfinite(s)
                    info["planted_ic"] = W.day_ic(s[k], pan.signal[k], np.nonzero(k)[0])
                (out / f"{q}.json").write_text(json.dumps(info), encoding="utf-8")
                np.save(out / f"{q}.npy", s[te])
                print(out.name, q, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
