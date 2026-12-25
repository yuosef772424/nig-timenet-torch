"""Round LOSS080 (owner 2026-12-25): MASTER and MANY trained on until the TRAINING loss is at or under ``--stop``, with
every epoch kept. ``python lab/xs/xs_more.py ROOT OUT master|many|manyabs|masterabs SEED QUARTERS [--stop 0.8] [--epochs 120]``.
QUARTERS: a comma list. Writes OUT/KIND_sSEED/QUARTER/: ``eNNN.npz`` (scores of the test and the validation days after
that epoch, half precision), ``eNNN.pt`` (weights, half precision) and ``log.jsonl`` (one line an epoch, ``done`` in the
last). A finished quarter is skipped; an unfinished one starts again.
MASTER is the training of xs_master.py (the same seed gives the same path), only its stop is moved. MANY is the training
of lab/arch with a constant rate (the recorded one falls to 0 at epoch 24, so it cannot go on). The training loss is the
one each script reports: dropout on, mean over the steps of the epoch. ``--probe``: no scores, no weights, the log only.
``--every K``: scores every K epochs, at the first epoch under each of MARKS and at the last. ``manyabs``, ``masterabs`` (part C): the
label is the coin's own five-day move, the day's mean left in; ``--cosine``: the rate falls to 0 at --epochs."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "arch")]
import xs_run as R  # noqa: E402

BACK = 8
MARKS = (0.95, 0.90, 0.85, 0.80)


def ic_of(scores: dict[int, np.ndarray], y: np.ndarray, u: np.ndarray) -> float:
    return float(np.nanmean([pd.Series(p).corr(pd.Series(y[d][u[d]]), method="spearman") for d, p in scores.items()]))


def grid(scores: dict[int, np.ndarray], days: np.ndarray, u: np.ndarray) -> np.ndarray:
    s = np.full((len(days), u.shape[1]), np.nan, np.float32)
    for i, d in enumerate(days):
        if d in scores:
            s[i, u[d]] = scores[d]
    return s


class Master:
    """xs_master.py's fold, one ``epoch`` at a time."""

    def __init__(self, root: str, tmp: Path, dev: str, own: bool = False):
        import xs_master as M
        import xs_official
        xs_official.fetch("master", root)
        self.dev, self.own = dev, own
        m, uni, _, x, y = R.prepare(root, tmp)
        mk = M.market(m, uni)
        x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
        x[~np.isfinite(x)] = np.nan
        self.x, self.y, self.u, self.index = x, y.to_numpy(np.float32), uni.to_numpy(), y.index

    def fold(self, q: str, seed: int) -> None:
        from base_model import drop_extreme, zscore
        from master import MASTER
        _, tr, va, te = next(f for f in R.folds(self.index) if str(f[0]) == q)
        self.va, self.te = np.flatnonzero(va), np.flatnonzero(te)
        self.z = None                                              # one fold on the card at a time
        self.z = torch.from_numpy(R.robust_z(self.x, tr)).to(self.dev)
        torch.manual_seed(seed)
        self.rng, lab = np.random.default_rng(seed), torch.tensor(self.y)
        self.net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                          gate_input_start_index=158, gate_input_end_index=221, beta=5).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), 1e-5)
        self.days, self.ready = np.flatnonzero(tr & (self.u.sum(axis=1) >= 40)), {}
        for d in self.days:
            c = np.flatnonzero(self.u[d] & np.isfinite(self.y[d]))
            keep, v = drop_extreme(lab[d][c])
            self.ready[d] = torch.from_numpy(c[keep.numpy()]).to(self.dev), (v / 0.10 if self.own else zscore(v)).to(self.dev)

    def epoch(self) -> float:
        self.net.train()
        tot = torch.zeros((), dtype=torch.float64, device=self.dev)
        for i in self.rng.permutation(len(self.days)):
            d = self.days[i]
            c, want = self.ready[d]
            loss = ((self.net(self.z[d - BACK + 1:d + 1][:, c].transpose(0, 1)) - want) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.net.parameters(), 3.0)
            self.opt.step()
            tot += loss.detach()
        return float(tot / len(self.days))

    def scores(self, days: np.ndarray) -> dict[int, np.ndarray]:
        self.net.eval()
        with torch.no_grad():
            return {d: self.net(self.z[d - BACK + 1:d + 1][:, np.flatnonzero(self.u[d])].transpose(0, 1)).cpu().numpy()
                    for d in days if self.u[d].sum() >= 20}

    def weights(self) -> dict:
        return self.net.state_dict()


class Many:
    """lab/arch/arch_train.py's arm ``many``, one ``epoch`` at a time, the rate constant."""

    def __init__(self, root: str, tmp: Path, dev: str, own: bool = False, cosine: int = 0):
        self.root, self.dev, self.own, self.cosine = root, dev, own, cosine

    def loss(self, p: torch.Tensor, y: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if not self.own:
            return self.T.loss_of(p, y, g)
        k = p.shape[1]                                             # one loss a member, as in arch_train.loss_of
        gg = (g[:, None] + torch.arange(k, device=g.device) * (g.max() + 1)).T.reshape(-1)
        return self.T.xs_loss.abs_mse(p.T.reshape(-1), y.repeat(k), gg)

    def fold(self, q: str, seed: int) -> None:
        import arch_train as T
        self.T, self.data = T, None
        self.data = T.Data(self.root, pd.Period(q), self.dev)
        self.u, self.y = self.data.ok, self.data.path[..., -1]
        self.va, self.te = np.flatnonzero(self.data.va), np.flatnonzero(self.data.te)
        torch.manual_seed(seed)
        self.net = T.N.ARMS["many"]().to(self.dev)
        self.ema = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.opt = torch.optim.AdamW(self.net.parameters(), 1e-4, weight_decay=0.01)
        self.live = list(self.net.parameters())
        self.kept = [self.ema[k] for k, _ in self.net.named_parameters()]
        self.size, self.rng, self.step, self.past = self.data.full.sum(1), np.random.default_rng(seed), 0, 0
        self.days = np.flatnonzero(self.data.tr & (self.size >= 5))

    def epoch(self) -> float:
        self.net.train()
        plan = self.T.day_batches(self.days, self.size, self.rng)
        tot = torch.zeros((), dtype=torch.float64, device=self.dev)
        for i, days in enumerate(plan):
            if self.cosine:
                self.opt.param_groups[0]["lr"] = 0.5e-4 * (1 + np.cos(np.pi * (self.past + i / len(plan)) / self.cosine))
            b, g, n, y = self.data.batch(days, self.data.full)
            self.step += 1
            self.opt.zero_grad()
            loss = self.loss(self.net(b, g, n), y, g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.live, 1.0)
            self.opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(self.kept, self.live, 1 - min(0.999, (1 + self.step) / (10 + self.step)))
            tot += loss.detach()
        self.past += 1
        return float(tot / len(plan))

    def scores(self, days: np.ndarray) -> dict[int, np.ndarray]:
        return self.T.predict(self.data, {"many": self.net}, {"many": self.ema}, days)["many"]

    def weights(self) -> dict:
        return self.ema


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("kind", choices=("master", "many", "manyabs", "masterabs"))
    ap.add_argument("seed", type=int)
    ap.add_argument("quarters")
    ap.add_argument("--stop", type=float, default=0.80)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--cosine", action="store_true")
    a = ap.parse_args()
    dev, run = "cuda" if torch.cuda.is_available() else "cpu", None
    for q in a.quarters.split(","):
        w = a.out / f"{a.kind}_s{a.seed}" / q
        log = w / "log.jsonl"
        if log.exists() and log.read_text().rstrip().endswith('"done": true}'):
            continue
        w.mkdir(parents=True, exist_ok=True)
        for f in w.iterdir():
            f.unlink()
        run = run or (Master(a.root, w, dev, a.kind == "masterabs") if a.kind.startswith("master") else
                      Many(a.root, w, dev, a.kind == "manyabs", a.epochs if a.cosine else 0))
        run.fold(q, a.seed)
        t, low = time.time(), 9.0
        for e in range(1, a.epochs + 1):
            line = {"epoch": e, "train": round(run.epoch(), 5)}
            last = line["train"] <= a.stop or e == a.epochs
            mark = any(line["train"] <= k < low for k in MARKS)
            low = min(low, line["train"])
            if not a.probe:
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in run.weights().items()},
                           w / f"e{e:03d}.pt")
            if not a.probe and (e % a.every == 0 or mark or last):
                va, te = run.scores(run.va), run.scores(run.te)
                line["val_ic"] = round(ic_of(va, run.y, run.u), 4)
                np.savez_compressed(w / f"e{e:03d}.npz", test=grid(te, run.te, run.u).astype(np.float16),
                                    val=grid(va, run.va, run.u).astype(np.float16))
            line |= {"s": round(time.time() - t), "done": last}
            with log.open("a") as f:
                f.write(json.dumps(line) + "\n")
            if last:
                break
        print(time.strftime("%T"), a.kind, a.seed, q, json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
