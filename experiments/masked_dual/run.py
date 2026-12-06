"""Dual-loss experiment: masked reconstruction + Gaussian-NLL next-candle forecast (separate gradients).

Window of W=32 candles -> encoder -> z.
  loss_rec: 25% of candles (blocks of 3-4) replaced by a learned mask token, MSE on masked candles only.
  loss_fc : unmasked window -> z.detach() -> head -> (mu, logvar), Gaussian NLL against the return of candle 33.
Inference: affinity (10 random masks, percentile vs train errors), mu, exp(logvar), and a gated trading rule.

Usage: python run.py [--seeds 3] [--epochs 20] [--out results.json] [--ablate]
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

W = 32
FEES_PER_SIDE = 0.0008
HERE = Path(__file__).parent
FEATS = ["ret_c", "ret_o", "ret_h", "ret_l", "logvol", "dlogvol"]


# ----------------------------------------------------------------------------- data
def load_features(path: Path) -> np.ndarray:
    d = pd.read_csv(path)
    o, h, l, c, v = (d[k].to_numpy(float) for k in ["open", "high", "low", "close", "volume"])
    pc = np.r_[np.nan, c[:-1]]
    lv = np.log1p(v)
    f = np.stack([np.log(c / pc), np.log(o / pc), np.log(h / pc), np.log(l / pc), lv, np.r_[np.nan, np.diff(lv)]], 1)
    return f[1:]  # drop first (nan) row


def make_windows(f: np.ndarray, lo: int, hi: int, stride: int = 1):
    """windows whose 32 candles AND target candle lie inside [lo, hi)."""
    starts = np.arange(lo, hi - W, stride)
    idx = starts[:, None] + np.arange(W)[None]
    return f[idx], f[starts + W, 0]


def build(coins: list[str], fracs=(0.6, 0.2, 0.2), train_stride=2):
    feats = [load_features(HERE / "data" / f"{c}_1h.csv") for c in coins]
    n = min(len(f) for f in feats)
    a = int(n * fracs[0]); nv = int(n * fracs[1])
    seg = {"train": (0, a), "val": (a + W, a + W + nv)}          # >= W candles gap between parts
    seg["test"] = (seg["val"][1] + W, n)
    # train statistics (candle level, train segment only)
    tr = np.concatenate([f[:a] for f in feats])
    mean, std = tr.mean(0), tr.std(0)
    out = {}
    for k, (lo, hi) in seg.items():
        X, y = [], []
        for f in feats:
            fn = (f - mean) / std
            x, t = make_windows(fn, lo, hi, train_stride if k == "train" else 1)
            X.append(x); y.append(t)
        out[k] = (torch.tensor(np.concatenate(X), dtype=torch.float32), torch.tensor(np.concatenate(y), dtype=torch.float32))
    meta = dict(mean=mean, std=std, n_candles=n, seg=seg, sizes={k: len(v[1]) for k, v in out.items()})
    return out, meta


# ----------------------------------------------------------------------------- masks
def block_mask(B: int, rng: np.random.Generator, ratio=0.25) -> torch.Tensor:
    """True = hidden. Blocks of 3-4 contiguous candles until ratio*W candles are hidden (trimmed to exactly that)."""
    target = int(round(ratio * W))
    m = np.zeros((B, W), bool)
    for i in range(B):
        while m[i].sum() < target:
            L = int(rng.integers(3, 5)); s0 = int(rng.integers(0, W - L + 1))
            m[i, s0:s0 + L] = True
        extra = int(m[i].sum()) - target
        if extra > 0:
            m[i, np.flatnonzero(m[i])[-extra:]] = False
    return torch.from_numpy(m)


# ----------------------------------------------------------------------------- model
class DualModel(nn.Module):
    def __init__(self, F: int, d=64, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(F, d)
        self.mask_token = nn.Parameter(torch.randn(d) * 0.02)
        self.pos = nn.Parameter(torch.randn(W, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.dec = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, F))   # z (B,W,d) -> (B,W,F)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 2))

    def encode(self, x, mask=None):
        h = self.inp(x)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token.expand_as(h), h)
        return self.norm(self.enc(h + self.pos))

    def pool(self, z):
        return torch.cat([z.mean(1), z[:, -1]], -1)

    def forecast(self, z):
        mu, logvar = self.head(self.pool(z)).unbind(-1)
        return mu, logvar.clamp(-6, 4)


def gnll(mu, logvar, y):
    return 0.5 * (logvar + (y - mu) ** 2 * torch.exp(-logvar)).mean()


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(data, F, seed, epochs, detach=True, bs=256, lr=1e-3, log=None, d=64, layers=2):
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    m = DualModel(F, d=d, layers=layers).to(DEV)
    pool = block_mask(40000, rng).to(DEV)          # pre-generated block masks, sampled per batch (fast on GPU)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(len(data["train"][1]) / bs))
    Xtr, ytr = (t.to(DEV) for t in data["train"]); Xv, yv = (t.to(DEV) for t in data["val"])
    vmask = block_mask(len(Xv), np.random.default_rng(123)).to(DEV)
    best, best_state = 1e9, None
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(DEV)
        for i in range(0, len(perm), bs):
            ix = perm[i:i + bs]; x, y = Xtr[ix], ytr[ix]
            mk = pool[torch.randint(0, len(pool), (len(ix),), device=DEV)]
            z_m = m.encode(x, mk)
            rec = (m.dec(z_m) - x) ** 2
            loss_rec = rec[mk].mean()
            z_c = m.encode(x)                       # unmasked pass for the forecast
            mu, lv = m.forecast(z_c.detach() if detach else z_c)
            loss_fc = gnll(mu, lv, y)
            loss = loss_rec + loss_fc
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            vr_s, vf_s, nv = 0.0, 0.0, 0
            for j in range(0, len(Xv), 2048):          # chunked: the whole val set at once does not fit next to a second job
                xv, yb, mk_v = Xv[j:j + 2048], yv[j:j + 2048], vmask[j:j + 2048]
                vr_s += ((m.dec(m.encode(xv, mk_v)) - xv) ** 2)[mk_v].sum().item() / F
                mu, lv = m.forecast(m.encode(xv))
                vf_s += gnll(mu, lv, yb).item() * len(xv); nv += len(xv)
            vr = vr_s / (vmask.sum().item()); vf = vf_s / nv
        if log: log(f"  ep{ep:02d} rec_tr={loss_rec.item():.3f} fc_tr={loss_fc.item():.3f} | val rec={vr:.3f} nll={vf:.4f}")
        if vr + vf < best:
            best, best_state = vr + vf, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    return m


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def infer(m: DualModel, X: torch.Tensor, n_masks=10, seed=7, bs=2048):
    g = np.random.default_rng(seed)
    mus, lvs, errs = [], [], []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(DEV)
        mu, lv = m.forecast(m.encode(x))
        e = torch.zeros(len(x), device=DEV)
        for _ in range(n_masks):
            mk = block_mask(len(x), g).to(DEV)
            r = ((m.dec(m.encode(x, mk)) - x) ** 2).mean(-1)          # (B,W) per-candle error
            e += (r * mk).sum(1) / mk.sum(1)
        mus.append(mu.cpu()); lvs.append(lv.cpu()); errs.append((e / n_masks).cpu())
    return torch.cat(mus).numpy(), torch.cat(lvs).numpy(), torch.cat(errs).numpy()


def pct_rank(ref: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(ref), v) / len(ref)


# ----------------------------------------------------------------------------- evaluation
def ic(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def forecast_stats(mu, lv, y, y_train_mean, y_train_var, rv_var=None):
    var = np.exp(lv)
    nll = float(0.5 * (lv + (y - mu) ** 2 / var).mean())
    base = float(0.5 * (np.log(y_train_var) + (y - y_train_mean) ** 2 / y_train_var).mean())
    z = (y - mu) / np.sqrt(var)
    rv = None
    if rv_var is not None:   # trailing realised-variance Gaussian (no model): does the net beat plain volatility clustering?
        rv = float(0.5 * (np.log(rv_var) + (y - y_train_mean) ** 2 / rv_var).mean())
    return dict(nll=nll, nll_base=base, nll_rv=rv, dnll=base - nll, dnll_vs_rv=(rv - nll) if rv is not None else None, ic=ic(mu, y), dir_acc=float((np.sign(mu) == np.sign(y)).mean()),
                r2=float(1 - ((y - mu) ** 2).sum() / ((y - y_train_mean) ** 2).sum()),
                z_std=float(z.std()), cov68=float((np.abs(z) < 1).mean()), cov95=float((np.abs(z) < 1.96).mean()))


def trade(mu_raw, y_raw, sel):
    """long if mu>0 else short, hold one candle, pay fees both sides. Returns dict on selected rows."""
    pos = np.sign(mu_raw[sel]); r = pos * y_raw[sel] - 2 * FEES_PER_SIDE
    gross = pos * y_raw[sel]
    n = int(sel.sum())
    if n < 20:
        return dict(n=n, net_bps=float("nan"), gross_bps=float("nan"), t=float("nan"), total=float("nan"))
    t = r.mean() / (r.std(ddof=1) / math.sqrt(n) + 1e-12)
    return dict(n=n, net_bps=float(r.mean() * 1e4), gross_bps=float(gross.mean() * 1e4), t=float(t), total=float(r.sum()))


def pick_rule(val, thr_grid, min_trades=50):
    """grid on val: affinity pct (<= q_rec), uncertainty pct (<= q_unc), |mu| >= thr. Maximise val net mean-per-trade * sqrt(n)."""
    best, bp = -1e9, None
    for qr in [0.5, 0.7, 0.9, 1.0]:
        for qu in [0.3, 0.5, 0.7, 1.0]:
            for th in thr_grid:
                sel = (val["rec_pct"] <= qr) & (val["unc_pct"] <= qu) & (np.abs(val["mu_raw"]) >= th)
                if sel.sum() < min_trades: continue
                r = trade(val["mu_raw"], val["y_raw"], sel)
                score = r["net_bps"] * math.sqrt(r["n"])
                if score > best: best, bp = score, dict(q_rec=qr, q_unc=qu, thr=float(th))
    return bp


def ridge_baseline(data, k=8, lam=10.0):
    """Linear reference: ridge on the last k candles of ret_c + realised vol of the window -> next return."""
    def feat(X):
        X = X.numpy(); return np.concatenate([X[:, -k:, 0], np.abs(X[:, :, 0]).mean(1, keepdims=True), np.ones((len(X), 1))], 1)
    A = feat(data["train"][0]); y = data["train"][1].numpy()
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
    res = {}
    for k_ in ["val", "test"]:
        p = feat(data[k_][0]) @ w; yy = data[k_][1].numpy()
        res[k_] = dict(ic=ic(p, yy), dir_acc=float((np.sign(p) == np.sign(yy)).mean()))
    return res


def run_one(data, meta, seed, epochs, detach, log, d=64, layers=2):
    F = data["train"][0].shape[-1]
    t0 = time.time()
    m = train_model(data, F, seed, epochs, detach, log=log, d=d, layers=layers)
    out = {}
    mean0, std0 = meta["mean"][0], meta["std"][0]
    # reference distribution of reconstruction error: train windows
    _, _, e_tr = infer(m, data["train"][0][::3])
    inf = {}
    for k in ["val", "test"]:
        mu, lv, e = infer(m, data[k][0])
        y = data[k][1].numpy()
        inf[k] = dict(mu=mu, lv=lv, err=e, y=y, mu_raw=mu * std0 + mean0, y_raw=y * std0 + mean0,
                      rec_pct=pct_rank(e_tr, e), unc=np.exp(lv))
    unc_ref = inf["val"]["unc"]
    for k in inf:
        inf[k]["unc_pct"] = pct_rank(unc_ref, inf[k]["unc"])
    ytr = data["train"][1].numpy()
    for k in ["val", "test"]:
        out[k] = forecast_stats(inf[k]["mu"], inf[k]["lv"], inf[k]["y"], ytr.mean(), ytr.var(),
                                (data[k][0][:, :, 0] ** 2).mean(1).numpy().clip(1e-3) * 1.0)
    # reconstruction quality on test vs trivial baselines (zero = train mean; copy-previous-candle)
    out["rec"] = dict(test_masked_mse=float(inf["test"]["err"].mean()), train_masked_mse=float(e_tr.mean()),
                      val_masked_mse=float(inf["val"]["err"].mean()), mean_baseline=1.0)
    # does the diagnostics carry information? forecast skill per bucket (test)
    te = inf["test"]
    def bucket(key, nb=4):
        qs = np.quantile(te[key], np.linspace(0, 1, nb + 1)); res = []
        for i in range(nb):
            s = (te[key] >= qs[i]) & (te[key] <= qs[i + 1] if i == nb - 1 else te[key] < qs[i + 1])
            res.append(dict(n=int(s.sum()), ic=ic(te["mu"][s], te["y"][s]), abs_y_bps=float(np.abs(te["y_raw"][s]).mean() * 1e4),
                            nll=float(0.5 * (te["lv"][s] + (te["y"][s] - te["mu"][s]) ** 2 / te["unc"][s]).mean())))
        return res
    out["buckets"] = dict(rec_err=bucket("err"), unc=bucket("unc"))
    out["corr_rec_unc"] = ic(inf["val"]["err"], inf["val"]["unc"])
    out["corr_rec_absy"] = ic(te["err"], np.abs(te["y"]))
    out["corr_unc_absy"] = ic(te["unc"], np.abs(te["y"]))
    # trading
    thr_grid = np.quantile(np.abs(inf["val"]["mu_raw"]), [0, 0.5, 0.7, 0.8, 0.9, 0.95])
    thr_cost = 2 * FEES_PER_SIDE
    rules = {}
    for name, f in {
        "all": lambda d: np.ones(len(d["y"]), bool),
        "mu>cost": lambda d: np.abs(d["mu_raw"]) >= thr_cost,
    }.items():
        rules[name] = {k: trade(inf[k]["mu_raw"], inf[k]["y_raw"], f(inf[k])) for k in ["val", "test"]}
    rule = pick_rule(inf["val"], thr_grid)
    if rule:
        sel = lambda d: (d["rec_pct"] <= rule["q_rec"]) & (d["unc_pct"] <= rule["q_unc"]) & (np.abs(d["mu_raw"]) >= rule["thr"])
        rules["gated(val-tuned)"] = {k: trade(inf[k]["mu_raw"], inf[k]["y_raw"], sel(inf[k])) for k in ["val", "test"]}
        rules["gated(val-tuned)"]["params"] = rule
        # same |mu| threshold but without the two gates -> does gating add anything?
        nog = lambda d: np.abs(d["mu_raw"]) >= rule["thr"]
        rules["mu-only(same thr)"] = {k: trade(inf[k]["mu_raw"], inf[k]["y_raw"], nog(inf[k])) for k in ["val", "test"]}
    out["rules"] = rules
    out["ridge"] = ridge_baseline(data)
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--coins", default="BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--train-stride", type=int, default=2)
    ap.add_argument("--placebo", action="store_true", help="control: shuffle the targets inside each split (no relation window->y)")
    ap.add_argument("--ablate", action="store_true", help="also run the joint (no detach) variant")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    a = ap.parse_args()
    torch.set_num_threads(4); print('device', DEV, flush=True)
    data, meta = build(a.coins.split(","), train_stride=a.train_stride)
    if a.placebo:
        pg = torch.Generator().manual_seed(999)
        data = {k: (X, y[torch.randperm(len(y), generator=pg)]) for k, (X, y) in data.items()}
    print("windows", meta["sizes"], "candles/coin", meta["n_candles"], flush=True)
    res = {"meta": dict(sizes=meta["sizes"], coins=a.coins, epochs=a.epochs, d=a.d, layers=a.layers, placebo=a.placebo, device=str(DEV)), "runs": {}}
    variants = [("detach", True)] + ([("joint", False)] if a.ablate else [])
    for name, det in variants:
        res["runs"][name] = []
        for s in range(a.seeds):
            print(f"== {name} seed {s}", flush=True)
            r = run_one(data, meta, s, a.epochs, det, log=print if s == 0 and name == "detach" else None, d=a.d, layers=a.layers)
            print(f"   test dNLL={r['test']['dnll']:+.4f} IC={r['test']['ic']:+.4f} rec_mse={r['rec']['test_masked_mse']:.3f} ({r['secs']:.0f}s)", flush=True)
            res["runs"][name].append(r)
            Path(a.out).write_text(json.dumps(res, indent=1, default=float))   # incremental: a recycled runtime loses at most one seed
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
