"""XS1 arms KZ and KF: Kronos-small zero-shot and after its official two-stage fine-tuning.
``python lab/xs/xs_kronos.py ROOT OUT --mode zero|tune [--seed 0]``. Judged from 2024-07-01 only: the published weights
have seen data to June 2024."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_data as X  # noqa: E402
import xs_official  # noqa: E402

BACK, AHEAD, CLIP = 90, 5, 5.0
CUT, VAL = pd.Timestamp("2024-07-01"), pd.Timestamp("2024-01-01")


def stamps(days: pd.DatetimeIndex) -> np.ndarray:
    d = days - X.DAY                                               # a row holds the bar of the day before
    return np.stack([d.minute, d.hour, d.weekday, d.day, d.month], axis=1).astype(np.float32)


def windows(ok: np.ndarray, n: int) -> np.ndarray:
    """(last row, coin) of every run of ``n`` complete bars."""
    run = pd.DataFrame(ok.astype(float)).rolling(n).sum().to_numpy()
    return np.argwhere(run == n)


def cut(x: np.ndarray, rows: np.ndarray, n: int, past: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.stack([x[d - n + 1:d + 1, c] for d, c in rows])
    mu, sd = w[:, :past].mean(axis=1, keepdims=True), w[:, :past].std(axis=1, keepdims=True)
    return np.clip((w - mu) / (sd + 1e-5), -CLIP, CLIP).astype(np.float32), mu, sd


def lighter(fn):
    """``fn`` in bfloat16 with full-precision outputs: 1.9 times the speed on an L4 (a larger batch gives nothing)."""
    def run(*args):
        with torch.autocast("cuda", torch.bfloat16):
            out = fn(*args)
        return tuple(t.float() for t in out) if isinstance(out, tuple) else out.float()
    return run


def tune(net, step, rows_tr, rows_va, get, lr: float, epochs: int, per_epoch: int, clip: float,
         seed: int, say: str):
    """The shared loop of the two official stages: AdamW, OneCycle, batch 50, the best validation loss kept."""
    rng = np.random.default_rng(seed)
    per_epoch = min(per_epoch, len(rows_tr) // 50)
    betas = (0.9, 0.95) if say == "predictor" else (0.9, 0.999)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.1, betas=betas)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, steps_per_epoch=per_epoch, epochs=epochs, pct_start=0.03,
                                              div_factor=10)
    va = rows_va[np.random.default_rng(0).permutation(len(rows_va))[:50 * min(100, len(rows_va) // 50)]]
    best, state, t0 = np.inf, None, time.time()
    for e in range(epochs):
        net.train()
        for _ in range(per_epoch):
            loss = step(net, *get(rows_tr[rng.integers(0, len(rows_tr), 50)]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([step(net, *get(va[i:i + 50]), True).item() for i in range(0, len(va), 50)]))
        print(f"{say} epoch {e} train {loss.item():.4f} val {v:.4f} {time.time() - t0:.0f} s", flush=True)
        if v < best:
            best, state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("zero", "tune"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per-epoch", type=int, default=2000)
    ap.add_argument("--days", type=int, default=0, help="a smoke run: only the first N judged days")
    a = ap.parse_args()
    xs_official.fetch("kronos", a.root)
    from model.kronos import Kronos, KronosTokenizer, auto_regressive_inference
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = X.load(a.root)
    uni = X.universe(m).to_numpy()
    m["vol"] = m["qv"] / m["vwap"]
    x = np.stack([m[k].to_numpy() for k in ("o", "h", "l", "c", "vol", "qv")], axis=2)
    days, ok = m["c"].index, np.isfinite(x).all(axis=2)
    st = stamps(days.append(pd.date_range(days[-1] + X.DAY, periods=AHEAD, freq="D")))
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(dev).eval()
    net = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(dev).eval()

    kept = out / f"KF_s{a.seed}.pt"                                # a cut runtime does not lose the training
    if a.mode == "tune" and kept.exists():
        state = torch.load(kept, map_location=dev)
        tok.load_state_dict(state["tok"])
        net.load_state_dict(state["net"])
        print("fine-tuned weights loaded", flush=True)
    elif a.mode == "tune":
        n = BACK + AHEAD + 1
        rows = windows(ok & (m["qv"].to_numpy() > 0), n)
        when = days[rows[:, 0]]
        tr, va = rows[when < VAL], rows[(when >= VAL + pd.Timedelta(days=n)) & (when < CUT)]
        print("windows: train", len(tr), "validation", len(va), flush=True)

        def get(r):
            w = torch.from_numpy(cut(x, r, n, BACK)[0]).to(dev)
            return w, torch.from_numpy(np.stack([st[d - n + 1:d + 1] for d, _ in r])).to(dev)

        def tok_step(t, w, s, val=False):
            (z_pre, z), bsq, _, _ = t(w)
            rec = torch.nn.functional.mse_loss(z, w)
            return rec if val else (torch.nn.functional.mse_loss(z_pre, w) + rec + bsq) / 2

        def net_step(k, w, s, val=False):
            with torch.no_grad():
                a0, a1 = tok.encode(w, half=True)
            o0, o1 = k(a0[:, :-1], a1[:, :-1], s[:, :-1])
            return k.head.compute_loss(o0, o1, a0[:, 1:], a1[:, 1:])[0]

        tune(tok, tok_step, tr, va, get, 2e-4, a.epochs, a.per_epoch, 2.0, a.seed, "tokenizer")
        tune(net, net_step, tr, va, get, 4e-5, a.epochs, a.per_epoch, 3.0, a.seed, "predictor")
        torch.save({"tok": tok.state_dict(), "net": net.state_dict()}, kept)

    if dev == "cuda":                                              # forecasts only, not the training
        net.decode_s1, net.decode_s2 = lighter(net.decode_s1), lighter(net.decode_s2)
    rows = windows(ok, BACK)
    rows = rows[uni[rows[:, 0], rows[:, 1]] & (days[rows[:, 0]] >= CUT)]
    if a.days:
        rows = rows[days[rows[:, 0]] < CUT + a.days * X.DAY]
    pct, z = np.full(uni.shape, np.nan, np.float32), np.full(uni.shape, np.nan, np.float32)
    t0, size = time.time(), 160 if dev == "cuda" else 32
    for i in range(0, len(rows), size):
        r = rows[i:i + size]
        w, mu, sd = cut(x, r, BACK, BACK)
        past = torch.from_numpy(np.stack([st[d - BACK + 1:d + 1] for d, _ in r])).to(dev)
        fut = torch.from_numpy(np.stack([st[d + 1:d + 1 + AHEAD] for d, _ in r])).to(dev)
        p = auto_regressive_inference(tok, net, torch.from_numpy(w).to(dev), past, fut, 512, AHEAD, clip=5, T=0.6,
                                      top_k=0, top_p=0.9, sample_count=5)[:, -1, 3]
        close = x[r[:, 0], r[:, 1], 3]
        z[r[:, 0], r[:, 1]] = p - w[:, -1, 3]
        pct[r[:, 0], r[:, 1]] = (p * (sd[:, 0, 3] + 1e-5) + mu[:, 0, 3]) / close - 1
        if i // size % 50 == 0:
            print(f"{i + len(r)} / {len(rows)} windows {time.time() - t0:.0f} s", flush=True)
    tag = "KZ" if a.mode == "zero" else f"KF_s{a.seed}"
    np.savez_compressed(out / f"{tag}.npz", pct=pct, z=z)


if __name__ == "__main__":
    main()
