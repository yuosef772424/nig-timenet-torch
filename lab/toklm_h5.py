"""TOKH5 (lead's step of TOKCRYPTO, owner "do your proposal" 2026-12-12): PANEL-Z with the book's horizon as the
target. The inputs stay PANEL-Z's (one z token a bar: the coin's move against the timestamp's mean in units of the
dispersion); at EVERY position t the model predicts the token of Z5_t = (r_{t+1..t+5} - mkt5_t) / disp5_t, the coin's
next 5-bar move against the other coins in units of their dispersion (its own 1000 TRAIN-quantile bins), instead of the
next bar's z. Causal attention keeps position t on bars <= t; a label whose 5 bars end after the fold's train end is
ignored (-100). MTP: from h_t and the embedding of bar t+1, predict Z5_{t+1}. Everything else is toklm_panel's (the V3
recipe at width 32, one pass, the scaling-law lr / batch, 120 training coins). Score: the expected Z5 at the last bar.
Usage: python lab/toklm_h5.py [--feats z|all] [--width 32] [--seed 0] [--note text]"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time as _time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from run import EMBARGO, TRIALS, book_days, profile, rank_ic, windows  # noqa: E402
from toklm import BAR, Balance, V, phase_returns  # noqa: E402
from toklm_panel import FEATS, PanelNet, panel_features, ts_corr  # noqa: E402
from toklm_v3 import (  # noqa: E402
    ALL_RAW,
    F_BATCH,
    F_CONST,
    F_COSINE,
    PHASES_ALL,
    RUNS,
    activated_nonembed,
    config,
    lr_factor,
    scaling,
    seq_balance,
)

H = 5
MIN_COINS = 5


def add_z5(pf: pd.DataFrame) -> pd.DataFrame:
    """Z5 on each coin's own grid: the sum of its next H returns against the timestamp's cross-section (the label of
    bar t is known at t + H bars)."""
    pf = pf.sort_values(["coin", "time"]).copy()
    pf["r5f"] = pf.groupby("coin")["r"].transform(lambda s: sum(s.shift(-k) for k in range(1, H + 1)))
    ok = pf.groupby("coin")["time"].transform(lambda t: (t.shift(-H) - t) == H * BAR)   # no hole in the next H bars
    pf.loc[~ok, "r5f"] = np.nan
    g = pf.groupby("time")["r5f"]
    n = g.transform("count")
    pf["z5"] = (pf["r5f"] - g.transform("mean")) / g.transform("std")
    pf.loc[n < MIN_COINS, "z5"] = np.nan
    return pf


def tokenise(pf, feats, train_end):
    tr = pf[pf["time"] <= train_end]
    edges = {f: np.quantile(tr[f].dropna().to_numpy(), np.linspace(0, 1, V + 1)[1:-1]) for f in feats}
    lab = pf.loc[pf["time"] + H * BAR <= train_end, "z5"].dropna().to_numpy()
    edges["z5"] = np.quantile(lab, np.linspace(0, 1, V + 1)[1:-1])
    tok = np.searchsorted(edges["z5"], lab, side="right")
    med = pd.Series(lab).groupby(tok).median()
    return edges, np.interp(np.arange(V), med.index.to_numpy(), med.to_numpy())


def series(pf, feats, edges, train_end):
    """{coin: (times, input tokens (T, K) with -1 for NaN, label tokens (T,) with -100 where unknown or past
    ``train_end``)}."""
    out = {}
    for coin, g in pf.groupby("coin", sort=True):
        g = g.sort_values("time")
        cols = []
        for f in feats:
            v = g[f].to_numpy()
            tk = np.searchsorted(edges[f], v, side="right")
            tk[np.isnan(v)] = -1
            cols.append(tk)
        v = g["z5"].to_numpy()
        lab = np.searchsorted(edges["z5"], v, side="right")
        t = g["time"].to_numpy()
        lab[np.isnan(v) | (t + np.timedelta64(H * 4, "h") > np.datetime64(train_end))] = -100
        out[coin] = (t, np.stack(cols, 1).astype(np.int64), lab.astype(np.int64))
    return out


def chunks(ser, ctx, train_end, rng):
    xs, ys = [], []
    for t, tok, lab in ser.values():
        o = int(rng.integers(0, ctx))
        n = (len(tok) - o) // ctx
        if n <= 0:
            continue
        s = np.arange(n) * ctx + o
        cc, ll = tok[o:o + n * ctx].reshape(n, ctx, -1), lab[o:o + n * ctx].reshape(n, ctx)
        ok = (cc >= 0).all((1, 2)) & (t[s + ctx - 1] <= np.datetime64(train_end)) & ((ll >= 0).sum(1) > 0)
        xs.append(cc[ok])
        ys.append(ll[ok])
    x, y = np.concatenate(xs), np.concatenate(ys)
    p = rng.permutation(len(x))
    return x[p], y[p]


class H5Net(PanelNet):
    def forward(self, x, y):
        self.routed = []
        e = self.embed(x)
        logits = self.lm(inputs_embeds=e).logits
        main = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1), ignore_index=-100)
        ml = self.mtp(self.lm, self._h0[:, :-1], e=e[:, 1:])
        lab = y[:, 1:]
        mtp = F.cross_entropy(ml.reshape(-1, V).float(), lab.reshape(-1), ignore_index=-100) \
            if (lab >= 0).any() else main * 0
        return main, mtp


def fit(ser, k, train_end, a, dev):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    xs, ys = chunks(ser, a.ctx, train_end, rng)
    d_tokens = float(xs.shape[0] * a.ctx)
    cfg = config(int(a.width))
    net = H5Net(cfg, True, k).to(dev)
    bal = Balance(net)
    n_act = activated_nonembed(net, cfg) - sum(p.numel() for p in net.extra.parameters())
    peak, b_tok, c = scaling(d_tokens, n_act, cfg, a.ctx)
    b_full = max(8, int(round(b_tok / a.ctx)))
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=0.1, betas=(0.9, 0.95))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    total = len(xs)
    steps_est = total / b_full
    warm = max(10 / max(steps_est, 1), 0.0085)
    seen, step, curve = 0, 0, []
    net.train()
    while seen < total:
        f = seen / total
        b = max(1, int(round(b_full * (0.2 + 0.8 * min(1.0, f / F_BATCH)))))
        x = torch.from_numpy(xs[seen:seen + b]).to(dev)
        y = torch.from_numpy(ys[seen:seen + b]).to(dev)
        for gr in opt.param_groups:
            gr["lr"] = peak * lr_factor(f, warm)
        lam = 0.3 if f < F_CONST else 0.1
        bal.gamma = 1e-3 if f < F_COSINE else 0.0
        with torch.autocast(**amp):
            main, mtp = net(x, y)
            loss = main + lam * mtp + seq_balance(net.routed, x.shape[0], cfg.num_experts_per_tok)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        bal.step()
        seen += x.shape[0]
        step += 1
        if step % max(1, int(steps_est // 8)) == 0 or seen >= total:
            curve.append((step, round(main.item(), 4), round(mtp.item(), 4)))
    info = (f"D {d_tokens / 1e6:.2f}M bars, K {k}, width {cfg.hidden_size}, active non-embed {n_act / 1e6:.3f}M, "
            f"C {c:.2e}, peak lr {peak:.2e}, batch {b_full} seqs, {step} steps")
    return net.eval(), info, curve, bal.load()


@torch.no_grad()
def score(net, ser, centres, te, ctx, dev):
    rows, ctxs = [], []
    for coin, g in te.groupby("coin"):
        if coin not in ser:
            continue
        t, tok, _ = ser[coin]
        pos = np.searchsorted(t, g["time"].to_numpy())
        ok = (pos < len(t)) & (pos >= ctx - 1)
        ok[ok] = t[pos[ok]] == g["time"].to_numpy()[ok]
        for i, p in zip(g.index[ok], pos[ok], strict=True):
            w = tok[p - ctx + 1:p + 1]
            if (w < 0).any():
                continue
            rows.append(i)
            ctxs.append(w)
    c = torch.tensor(centres, dtype=torch.float32, device=dev)
    res = {"mu": [], "sd": []}
    for i in range(0, len(ctxs), 1024):
        x = torch.from_numpy(np.stack(ctxs[i:i + 1024])).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = net.lm(inputs_embeds=net.embed(x)).logits[:, -1, :].float()
        p = F.softmax(logits, -1)
        m = p @ c
        res["mu"].append(m.cpu())
        res["sd"].append(((p @ c ** 2 - m ** 2).clamp_min(0).sqrt()).cpu())
    out = pd.DataFrame({k: torch.cat(v).numpy() for k, v in res.items()}, index=rows)
    return out.reindex(te.index)


def test_ce(net, ser, edges, te, ctx, dev) -> float:
    """Cross entropy of the realised Z5 token at the test bars (the labels exist once the 5 bars closed)."""
    tot, n = 0.0, 0
    with torch.no_grad():
        for coin, g in te.groupby("coin"):
            if coin not in ser:
                continue
            t, tok, _ = ser[coin]
            z5 = g.set_index("time")["z5"] if "z5" in g else None
            if z5 is None:
                continue
            pos = np.searchsorted(t, g["time"].to_numpy())
            keep = [(p, v) for p, v in zip(pos, z5.to_numpy(), strict=True)
                    if ctx - 1 <= p < len(t) and np.isfinite(v) and (tok[p - ctx + 1:p + 1] >= 0).all()]
            if not keep:
                continue
            x = torch.from_numpy(np.stack([tok[p - ctx + 1:p + 1] for p, _ in keep])).to(dev)
            y = torch.from_numpy(np.searchsorted(edges["z5"], np.array([v for _, v in keep]), side="right")).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = net.lm(inputs_embeds=net.embed(x)).logits[:, -1, :].float()
            tot += float(F.cross_entropy(lg, y, reduction="sum"))
            n += len(keep)
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="z", choices=["all", "z"])
    ap.add_argument("--width", default="32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--note", default="")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--max-folds", type=int, default=99)
    ap.add_argument("--raw-glob", default=f"{ALL_RAW}/*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    feats = FEATS if a.feats == "all" else ["z"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = _time.time()
    d = build()
    parts = [phase_returns(p, PHASES_ALL.replace("all", os.path.basename(p))) for p in sorted(glob.glob(a.raw_glob))]
    ph = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "coin", "off"])
    pf = add_z5(panel_features(ph))
    out = a.out or os.path.join(RUNS, f"tokh5_{a.feats}_w{a.width}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    print(f"training coins {pf['coin'].nunique()}, features {feats}, target Z{H}, run folder {out}", flush=True)
    days, ics, ics5, preds = [], [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)[:a.max_folds]):
        train_end = lo - EMBARGO - BAR
        edges, centres = tokenise(pf, feats, train_end)
        ser = series(pf, feats, edges, train_end)
        tf = _time.time()
        net, info, curve, load = fit(ser, len(feats), train_end, a, dev)
        secs = _time.time() - tf
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d["fwd5"].notna()]
        s = score(net, ser, centres, te, a.ctx, dev)
        p, tt = s["mu"].to_numpy(), te["time"].to_numpy()
        ic1, ic5 = rank_ic(p, te["fwd1"].to_numpy(), tt), rank_ic(p, te["fwd5"].to_numpy(), tt)
        lowvol = ts_corr(p, te["vol42"].to_numpy(), tt)
        bd = book_days(p, te, 5, 1)
        te_z = te.merge(pf[["time", "coin", "z5"]], on=["time", "coin"], how="left").set_index(te.index)
        ce = test_ce(net, ser, edges, te_z, a.ctx, dev)
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} {info}\n     test CE(Z5) {ce:.4f} (uniform {math.log(V):.3f}) | IC1 {ic1:+.4f} IC5 "
              f"{ic5:+.4f} | book5 SR/day {bd.mean() / bd.std():+.3f} | score~vol42 {lowvol:+.3f} | load {load}"
              f" | fit {secs:.0f} s", flush=True)
        print(f"     curve (step, main CE, MTP CE) {curve}", flush=True)
        fd = os.path.join(out, f"fold_{i}")
        os.makedirs(fd, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "config": net.lm.config.to_dict(), "feats": feats,
                    "edges": edges, "centres": centres, "args": vars(a)}, os.path.join(fd, "model.pt"))
        s.assign(time=te["time"], coin=te["coin"]).to_parquet(os.path.join(fd, "preds.parquet"))
        with open(os.path.join(fd, "report.json"), "w") as fh:
            json.dump({"info": info, "curve": curve, "load": load, "fit_seconds": round(secs, 1), "test_ce": ce,
                       "ic1": ic1, "ic5": ic5, "score_vol42": lowvol, "book5_sr_day": float(bd.mean() / bd.std())},
                      fh, indent=1)
        if i < 7:
            preds.append((p, te))
            days.append(bd)
            ics.append(ic1)
            ics5.append(ic5)
    s5 = pd.concat(days)
    sr, pos = s5.mean() / s5.std(), sum(x.mean() > 0 for x in days)
    print(f"== folds 0-6: IC1 {np.mean(ics):+.4f} IC5 {np.mean(ics5):+.4f} | book5 day {s5.mean() * 100:+.3f} % "
          f"SR/day {sr:+.4f} folds>0 {pos}/{len(days)} | {_time.time() - t0:.0f} s")
    prof = profile(np.concatenate([x for x, _ in preds]), pd.concat([y for _, y in preds]), 5, 1)
    print("   profile: " + prof)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump({"ic1": float(np.mean(ics)), "ic5": float(np.mean(ics5)), "sr_day": float(sr), "folds_pos": int(pos),
                   "profile": prof}, fh, indent=1)
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "model": f"tokh5-{a.feats}",
           "target": f"Z{H} token", "h": 5, "feats": "+".join(feats), "loss": "ce+mtp", "k": 1, "halflife": 0.0,
           "params": f"seed={a.seed} width={a.width} ctx={a.ctx}", "ic": round(np.mean(ics5), 5),
           "day_pct": round(s5.mean() * 100, 4), "sr_day": round(sr, 4), "folds_pos": pos, "holdout": a.holdout,
           "note": a.note}
    new = not os.path.exists(TRIALS)
    with open(TRIALS, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


if __name__ == "__main__":
    main()
