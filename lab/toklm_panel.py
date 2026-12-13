"""TOKPANEL (owner 2026-12-12): the old panel model's features in the DeepSeek LM. The panel runs (FOREST_MAP F1, rank
IC 0.086-0.107) fed every bar of every coin as cross_coin.RelativeInputs: [own, own - market mean, (own - mean) /
cross-sectional sd, market mean]; the dispersion (the sd of the timestamp's moves) sits in the third. TOKLM saw one
coin alone (toklm-001's named cause). Here a bar is FIVE tokens, each feature in its own 1000 TRAIN-quantile bins:
  z    = (r - mkt) / disp   the coin's move against the market in units of the dispersion (also the TARGET)
  r    = the coin's own 4 h log return
  dev  = r - mkt
  mkt  = the mean return of the timestamp's coins (the 120 feature-store coins listed then)
  disp = the cross-sectional sd of those returns (the dispersion)
The five embeddings are summed into the input (``inputs_embeds``: R1's code is unchanged; the z table is the model's
own ``embed_tokens``, the other four live beside it), and the model predicts the NEXT bar's z token: the coin's next
move relative to the others, which is what the market-neutral book trades. MTP predicts the z after that from the
next bar's summed embedding. Everything else is TOKLM-V3 at width 32 (V3-SCALE's size: the recipe, one pass, the
scaling-law lr / batch). Score: the expected next z. ``--feats z`` keeps the z token alone (the control).
Usage: python lab/toklm_panel.py [--feats all|z] [--width 32] [--seed 0] [--note text]"""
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
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from run import EMBARGO, TRIALS, book_days, profile, rank_ic, windows  # noqa: E402
from toklm import BAR, Balance, V, phase_returns  # noqa: E402
from toklm_v3 import (  # noqa: E402
    ALL_RAW,
    F_BATCH,
    F_CONST,
    F_COSINE,
    PHASES_ALL,
    RUNS,
    Net,
    activated_nonembed,
    config,
    lr_factor,
    scaling,
    seq_balance,
)

FEATS = ["z", "r", "dev", "mkt", "disp"]
MIN_COINS = 5                       # a timestamp with fewer coins has no cross-section (NaN)


def panel_features(ph: pd.DataFrame) -> pd.DataFrame:
    """Phase-0 returns of every coin -> (time, coin, z, r, dev, mkt, disp); a timestamp with fewer than 5 coins is
    NaN (no cross-section, MIN_COINS)."""
    x = ph[ph["off"] == 0][["time", "coin", "r"]].dropna().copy()
    g = x.groupby("time")["r"]
    n = g.transform("count")
    x["mkt"] = g.transform("mean").where(n >= MIN_COINS)
    x["disp"] = g.transform("std").where(n >= MIN_COINS)
    x["dev"] = x["r"] - x["mkt"]
    x["z"] = x["dev"] / x["disp"]
    return x[["time", "coin"] + FEATS]


def tokenise(pf: pd.DataFrame, feats, train_end):
    """Per feature: 999 TRAIN-quantile inner edges; the target's (z) bin medians."""
    tr = pf[pf["time"] <= train_end]
    edges = {f: np.quantile(tr[f].dropna().to_numpy(), np.linspace(0, 1, V + 1)[1:-1]) for f in feats}
    z = tr["z"].dropna().to_numpy()
    tok = np.searchsorted(edges["z"], z, side="right")
    med = pd.Series(z).groupby(tok).median()
    return edges, np.interp(np.arange(V), med.index.to_numpy(), med.to_numpy())


def series(pf: pd.DataFrame, feats, edges):
    """{coin: (times, tokens (T, K), -1 where NaN)} on the coin's own grid of bars."""
    out = {}
    for coin, g in pf.groupby("coin", sort=True):
        g = g.sort_values("time")
        cols = []
        for f in feats:
            v = g[f].to_numpy()
            tk = np.searchsorted(edges[f], v, side="right")
            tk[np.isnan(v)] = -1
            cols.append(tk)
        out[coin] = (g["time"].to_numpy(), np.stack(cols, 1).astype(np.int64))
    return out


def chunks(ser, ctx, train_end, rng):
    out = []
    for t, tok in ser.values():
        o = int(rng.integers(0, ctx))
        n = (len(tok) - o) // ctx
        if n <= 0:
            continue
        s = np.arange(n) * ctx + o
        cc = tok[o:o + n * ctx].reshape(n, ctx, -1)
        ok = (cc >= 0).all((1, 2)) & (t[s + ctx - 1] <= np.datetime64(train_end))
        out.append(cc[ok])
    a = np.concatenate(out)
    return a[rng.permutation(len(a))]


class PanelNet(Net):
    """Net with K tokens a bar: input embedding = embed_tokens(z) + sum of one table per other feature."""

    def __init__(self, cfg, mtp: bool, k: int):
        super().__init__(cfg, mtp)
        self.extra = nn.ModuleList(nn.Embedding(V, cfg.hidden_size) for _ in range(k - 1))
        for e in self.extra:
            nn.init.normal_(e.weight, std=cfg.initializer_range)

    def embed(self, x):
        e = self.lm.model.embed_tokens(x[..., 0])
        for j, tab in enumerate(self.extra):
            e = e + tab(x[..., j + 1])
        return e

    def forward(self, x):
        self.routed = []
        e = self.embed(x)
        logits = self.lm(inputs_embeds=e).logits
        y = x[..., 0]
        main = F.cross_entropy(logits[:, :-1].reshape(-1, V).float(), y[:, 1:].reshape(-1))
        if self.mtp is None:
            return main, None
        ml = self.mtp(self.lm, self._h0[:, :-2], e=e[:, 1:-1])
        return main, F.cross_entropy(ml.reshape(-1, V).float(), y[:, 2:].reshape(-1))


def fit(ser, k, train_end, a, dev):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    data = chunks(ser, a.ctx, train_end, rng)
    d_tokens = float(data.shape[0] * a.ctx)
    cfg = config(int(a.width))
    net = PanelNet(cfg, True, k).to(dev)
    bal = Balance(net)
    n_act = activated_nonembed(net, cfg) - sum(p.numel() for p in net.extra.parameters())
    peak, b_tok, c = scaling(d_tokens, n_act, cfg, a.ctx)
    b_full = max(8, int(round(b_tok / a.ctx)))
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=0.1, betas=(0.9, 0.95))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    total = len(data)
    steps_est = total / b_full
    warm = max(10 / max(steps_est, 1), 0.0085)
    seen, step, curve = 0, 0, []
    net.train()
    while seen < total:
        f = seen / total
        b = max(1, int(round(b_full * (0.2 + 0.8 * min(1.0, f / F_BATCH)))))
        x = torch.from_numpy(data[seen:seen + b]).to(dev)
        for gr in opt.param_groups:
            gr["lr"] = peak * lr_factor(f, warm)
        lam = 0.3 if f < F_CONST else 0.1
        bal.gamma = 1e-3 if f < F_COSINE else 0.0
        with torch.autocast(**amp):
            main, mtp = net(x)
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
    rows, ctxs, nxt = [], [], []
    for coin, g in te.groupby("coin"):
        if coin not in ser:
            continue
        t, tok = ser[coin]
        pos = np.searchsorted(t, g["time"].to_numpy())
        ok = (pos < len(t) - 1) & (pos >= ctx - 1)
        ok[ok] = t[pos[ok]] == g["time"].to_numpy()[ok]
        for i, p in zip(g.index[ok], pos[ok], strict=True):
            w = tok[p - ctx + 1:p + 1]
            if (w < 0).any() or tok[p + 1, 0] < 0:
                continue
            rows.append(i)
            ctxs.append(w)
            nxt.append(tok[p + 1, 0])
    c = torch.tensor(centres, dtype=torch.float32, device=dev)
    res = {"mu": [], "sd": [], "lp": []}
    for i in range(0, len(ctxs), 1024):
        x = torch.from_numpy(np.stack(ctxs[i:i + 1024])).to(dev)
        y = torch.tensor(nxt[i:i + 1024], device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = net.lm(inputs_embeds=net.embed(x)).logits[:, -1, :].float()
        p = F.softmax(logits, -1)
        m = p @ c
        res["mu"].append(m.cpu())
        res["sd"].append(((p @ c ** 2 - m ** 2).clamp_min(0).sqrt()).cpu())
        res["lp"].append(torch.log(p.gather(1, y[:, None]).squeeze(1) + 1e-12).cpu())
    out = pd.DataFrame({k: torch.cat(v).numpy() for k, v in res.items()}, index=rows)
    return out.reindex(te.index)


def ts_corr(a, b, t) -> float:
    df = pd.DataFrame({"a": a, "b": b, "t": t}).dropna()
    r = df.groupby("t")[["a", "b"]].rank()
    r["t"] = df["t"]
    return float(r.groupby("t").apply(lambda g: g["a"].corr(g["b"]), include_groups=False).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="all", choices=["all", "z"])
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
    pf = panel_features(ph)
    out = a.out or os.path.join(RUNS, f"tokpanel_{a.feats}_w{a.width}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    print(f"training coins {pf['coin'].nunique()}, features {feats}, run folder {out}", flush=True)
    days, ics, ics5, preds = [], [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)[:a.max_folds]):
        train_end = lo - EMBARGO - BAR
        edges, centres = tokenise(pf, feats, train_end)
        ser = series(pf, feats, edges)
        tf = _time.time()
        net, info, curve, load = fit(ser, len(feats), train_end, a, dev)
        secs = _time.time() - tf
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d["fwd5"].notna()]
        s = score(net, ser, centres, te, a.ctx, dev)
        p, tt = s["mu"].to_numpy(), te["time"].to_numpy()
        ic1, ic5 = rank_ic(p, te["fwd1"].to_numpy(), tt), rank_ic(p, te["fwd5"].to_numpy(), tt)
        lowvol = ts_corr(p, te["vol42"].to_numpy(), tt)
        bd = book_days(p, te, 5, 1)
        ce = -np.nanmean(s["lp"].to_numpy())
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} {info}\n     test CE(z) {ce:.4f} (uniform {math.log(V):.3f}) | IC1 {ic1:+.4f} IC5 "
              f"{ic5:+.4f} | book5 SR/day {bd.mean() / bd.std():+.3f} | score~vol42 {lowvol:+.3f} | load {load}"
              f" | fit {secs:.0f} s", flush=True)
        print(f"     curve (step, main CE, MTP CE) {curve}", flush=True)
        fd = os.path.join(out, f"fold_{i}")
        os.makedirs(fd, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "config": net.lm.config.to_dict(), "feats": feats,
                    "edges": edges, "centres": centres, "args": vars(a)}, os.path.join(fd, "model.pt"))
        s.assign(time=te["time"], coin=te["coin"]).to_parquet(os.path.join(fd, "preds.parquet"))
        with open(os.path.join(fd, "report.json"), "w") as fh:
            json.dump({"info": info, "curve": curve, "load": load, "fit_seconds": round(secs, 1), "test_ce": float(ce),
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
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "model": f"tokpanel-{a.feats}",
           "target": "next z token", "h": 5, "feats": "+".join(feats), "loss": "ce+mtp", "k": 1, "halflife": 0.0,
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
