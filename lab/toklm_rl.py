"""TOKRL (owner 2026-12-12: "can reinforcement learning be applied to our model" -> "do your proposal"): the R1 step
on our DeepSeek LM. Start from a trained base (PANEL-Z or TOKH5, the saved weights of each fold in lab_runs), and
fine-tune the LM itself as a POLICY with a reward from the market:
- the action of a coin at a bar is long / flat / short; its probability is the LM's own token mass at the last
  position: long = the top third of the target's tokens, short = the bottom third, flat = the middle (no new head:
  the policy IS the language model, as R1's answers are its tokens);
- reward = a x the coin's next-5-bar move against the timestamp's mean (return units) - 0.0004 x |a| (the lab book's
  cost a position); flat pays 0 and costs 0, so the policy can learn to abstain;
- ``--mode grpo`` (DeepSeek-R1 / GRPO): per context sample G = 8 actions, advantage = (r - group mean) / group sd,
  loss = -mean(A log pi(a)) + beta KL(pi || pi_ref) over the token distribution (beta 0.04, pi_ref = the base);
  ``--mode exact``: the same objective with the expected reward computed exactly (sum over the 3 actions), the
  noise-free control (the main model's payoff loss is this);
- contexts: every coin-bar of the 120 training coins whose context and 5-bar reward end before the fold's train end;
  AdamW lr 1e-4, batch 512 contexts, 400 steps, the experts' balance frozen.
Evaluation as the lab's (folds 0-6, the 23-coin panel): score = P(long) - P(short) in the h = 5, k = 1 book; printed:
the abstain book (long every coin whose most likely action is long, short every short, flat otherwise, equal weights,
5-bar hold, cost), the flat share, the score's rank correlation with vol42.
Usage: python lab/toklm_rl.py --base tokh5|panelz --mode grpo|exact [--seed 0] [--note text]"""
import argparse
import csv
import glob
import json
import os
import sys
import time as _time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from run import COST, EMBARGO, TRIALS, book_days, profile, rank_ic, windows  # noqa: E402
from toklm import BAR, V, phase_returns  # noqa: E402
from toklm_h5 import H, H5Net, add_z5  # noqa: E402
from toklm_panel import PanelNet, panel_features, ts_corr  # noqa: E402
from toklm_v3 import ALL_RAW, PHASES_ALL, RUNS, config  # noqa: E402

BASES = {"tokh5": ("tokh5_z_w32_seed0", H5Net), "panelz": ("tokpanel_z_w32_seed0", PanelNet)}
LO, HI = V // 3, V - V // 3            # token ids: short below LO, long from HI, flat in between


def actions_logp(logits):
    """log pi(short, flat, long) (B, 3) from the token logits (B, V)."""
    lp = F.log_softmax(logits.float(), -1)
    return torch.stack([lp[:, :LO].logsumexp(-1), lp[:, LO:HI].logsumexp(-1), lp[:, HI:].logsumexp(-1)], -1)


def coin_arrays(pf, edges):
    """{coin: (times, z tokens (T,), reward move dev5 (T,))}: dev5 = next-5-bar return minus the timestamp's mean."""
    pf = pf.copy()
    pf["dev5"] = pf["r5f"] - pf.groupby("time")["r5f"].transform("mean")
    out = {}
    for coin, g in pf.groupby("coin", sort=True):
        g = g.sort_values("time")
        v = g["z"].to_numpy()
        tk = np.searchsorted(edges["z"], v, side="right")
        tk[np.isnan(v)] = -1
        out[coin] = (g["time"].to_numpy(), tk.astype(np.int64), g["dev5"].to_numpy())
    return out


def train_contexts(arr, ctx, train_end):
    """(token arrays, index (N, 2) = [series, end position], reward moves (N,)): every context of ctx valid tokens
    whose bar and 5-bar reward end by ``train_end`` (indices, not copies: about 1 M contexts)."""
    toks, idx, ys = [], [], []
    lim = np.datetime64(train_end) - np.timedelta64(H * 4, "h")
    for t, tok, dv in arr.values():
        if len(tok) < ctx:
            continue
        bad = np.concatenate([[0], np.cumsum(tok < 0)])
        end = np.arange(ctx - 1, len(tok))
        ok = (bad[end + 1] - bad[end + 1 - ctx] == 0) & np.isfinite(dv[end]) & (t[end] <= lim)
        k = len(toks)
        toks.append(tok)
        idx.append(np.stack([np.full(ok.sum(), k), end[ok]], 1))
        ys.append(dv[end][ok])
    return toks, np.concatenate(idx), np.concatenate(ys)


def gather(toks, idx, ctx):
    return np.stack([toks[k][e - ctx + 1:e + 1] for k, e in idx])


def last_logits(net, x):
    # logits_to_keep=1: only the last position's logits (the policy acts there); all 128 x 1000 per context ran the
    # L4 out of memory at batch 512 with the reference model beside it (2026-12-12)
    return net.lm(inputs_embeds=net.embed(x[..., None]), logits_to_keep=1).logits[:, -1, :]


def rl(net, toks, idx, ys, a, dev):
    ref = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ref_net = type(net)(net.lm.config, net.mtp is not None, 1).to(dev)
    ref_net.load_state_dict(ref)
    ref_net.eval()
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if "mtp" not in n], lr=a.lr,
                            weight_decay=0.1, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    act_val = torch.tensor([-1.0, 0.0, 1.0], device=dev)
    curve = []
    net.train()
    for step in range(1, a.steps + 1):
        b = rng.integers(0, len(idx), a.batch)
        x = torch.from_numpy(gather(toks, idx[b], a.ctx)).to(dev)
        y = torch.from_numpy(ys[b]).float().to(dev)
        rew = y[:, None] * act_val[None, :] - COST * act_val.abs()[None, :]          # (B, 3): short, flat, long
        net.routed = []          # the Net's router hooks append every training forward (the balance loss's input,
        # unused here): without this reset they held 400 steps of graphs and ran the L4 out of memory (2026-12-12)
        with torch.autocast(**amp):
            lg = last_logits(net, x).float()
            with torch.no_grad():
                lg_ref = last_logits(ref_net, x).float()
        lpa = actions_logp(lg)
        if a.mode == "grpo":
            smp = torch.multinomial(lpa.exp(), a.group, replacement=True, generator=g)  # (B, G)
            r = rew.gather(1, smp)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-8)
            pg = -(adv * lpa.gather(1, smp)).mean()
        else:
            pg = -(lpa.exp() * rew).sum(1).mean() / (y.abs().mean() + 1e-8)        # scale-free like the advantage
        lp, lpr = F.log_softmax(lg, -1), F.log_softmax(lg_ref, -1)
        kl = (lp.exp() * (lp - lpr)).sum(-1).mean()
        loss = pg + a.beta * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % max(1, a.steps // 8) == 0:
            with torch.no_grad():
                er = (lpa.exp() * rew).sum(1).mean().item()
            curve.append((step, round(er * 1e4, 3), round(kl.item(), 4), round(lpa.exp()[:, 1].mean().item(), 3)))
    return net.eval(), curve


@torch.no_grad()
def policy_scores(net, arr, te, ctx, dev):
    rows, ctxs = [], []
    for coin, g in te.groupby("coin"):
        if coin not in arr:
            continue
        t, tok, _ = arr[coin]
        pos = np.searchsorted(t, g["time"].to_numpy())
        ok = (pos < len(t)) & (pos >= ctx - 1)
        ok[ok] = t[pos[ok]] == g["time"].to_numpy()[ok]
        for i, p in zip(g.index[ok], pos[ok], strict=True):
            w = tok[p - ctx + 1:p + 1]
            if (w >= 0).all():
                rows.append(i)
                ctxs.append(w)
    pa = []
    for i in range(0, len(ctxs), 1024):
        x = torch.from_numpy(np.stack(ctxs[i:i + 1024])).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            pa.append(actions_logp(last_logits(net, x)).exp().cpu())
    p = torch.cat(pa).numpy()
    return pd.DataFrame({"p_short": p[:, 0], "p_flat": p[:, 1], "p_long": p[:, 2]}, index=rows).reindex(te.index)


def abstain_book(s, te):
    """Every coin whose most likely action is long (short) held long (short) for 5 bars, equal weights inside a
    timestamp, 1/5 of the capital a cohort; per-capital day P&L, the flat share."""
    df = te[["time", "fwd5"]].join(s).dropna()
    df["yc"] = df["fwd5"] - df.groupby("time")["fwd5"].transform("mean")
    a = np.argmax(df[["p_short", "p_flat", "p_long"]].to_numpy(), 1) - 1
    df["a"] = a
    pos = df[df["a"] != 0]
    if pos.empty:
        return pd.Series(dtype=float), 1.0
    coh = pos.groupby("time").apply(lambda g: (g["a"] * g["yc"]).mean() - COST, include_groups=False)
    return (coh / 5).groupby(coh.index.floor("D")).sum(), float((a == 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="tokh5", choices=sorted(BASES))
    ap.add_argument("--mode", default="grpo", choices=["grpo", "exact"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--note", default="")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--max-folds", type=int, default=99)
    ap.add_argument("--raw-glob", default=f"{ALL_RAW}/*")
    ap.add_argument("--runs", default=RUNS)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = _time.time()
    d = build()
    parts = [phase_returns(p, PHASES_ALL.replace("all", os.path.basename(p))) for p in sorted(glob.glob(a.raw_glob))]
    ph = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "coin", "off"])
    pf = add_z5(panel_features(ph))
    base_dir, cls = BASES[a.base]
    out = os.path.join(a.runs, f"tokrl_{a.base}_{a.mode}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    print(f"base {base_dir}, mode {a.mode}, run folder {out}", flush=True)
    days, ics5, preds, adays = [], [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)[:a.max_folds]):
        train_end = lo - EMBARGO - BAR
        ck = torch.load(os.path.join(a.runs, base_dir, f"fold_{i}", "model.pt"), map_location=dev, weights_only=False)
        cfg = config(int(ck["args"]["width"]))
        net = cls(cfg, True, 1).to(dev)
        net.load_state_dict(ck["state_dict"])
        arr = coin_arrays(pf, ck["edges"])
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d["fwd5"].notna()]
        s0 = policy_scores(net, arr, te, a.ctx, dev)                                    # the base as a policy
        toks, idx, ys = train_contexts(arr, a.ctx, train_end)
        tf = _time.time()
        net, curve = rl(net, toks, idx, ys, a, dev)
        secs = _time.time() - tf
        s = policy_scores(net, arr, te, a.ctx, dev)
        tt = te["time"].to_numpy()
        p = (s["p_long"] - s["p_short"]).to_numpy()
        p0 = (s0["p_long"] - s0["p_short"]).to_numpy()
        ic5, ic5_0 = rank_ic(p, te["fwd5"].to_numpy(), tt), rank_ic(p0, te["fwd5"].to_numpy(), tt)
        bd, bd0 = book_days(p, te, 5, 1), book_days(p0, te, 5, 1)
        ab, flat = abstain_book(s, te)
        lowvol = ts_corr(p, te["vol42"].to_numpy(), tt)
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} {len(idx)} contexts | IC5 {ic5:+.4f} (base {ic5_0:+.4f}) | book5 SR/day "
              f"{bd.mean() / bd.std():+.3f} (base {bd0.mean() / bd0.std():+.3f}) | abstain book SR/day "
              f"{(ab.mean() / ab.std()) if len(ab) > 1 else float('nan'):+.3f} flat {flat:.2f} | score~vol42 "
              f"{lowvol:+.3f} | fit {secs:.0f} s", flush=True)
        print(f"     curve (step, E[reward] bp, KL, P(flat)) {curve}", flush=True)
        fd = os.path.join(out, f"fold_{i}")
        os.makedirs(fd, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "base": base_dir, "args": vars(a)}, os.path.join(fd, "model.pt"))
        s.assign(time=te["time"], coin=te["coin"]).to_parquet(os.path.join(fd, "preds.parquet"))
        with open(os.path.join(fd, "report.json"), "w") as fh:
            json.dump({"curve": curve, "ic5": ic5, "ic5_base": ic5_0, "book5_sr": float(bd.mean() / bd.std()),
                       "flat": flat, "fit_seconds": round(secs, 1)}, fh, indent=1)
        if i < 7:
            preds.append((p, te))
            days.append(bd)
            ics5.append(ic5)
            adays.append(ab)
        del net, ck
        if dev == "cuda":
            torch.cuda.empty_cache()
    s5 = pd.concat(days)
    sr, pos = s5.mean() / s5.std(), sum(x.mean() > 0 for x in days)
    traded = [x for x in adays if len(x) > 1]
    ab = pd.concat(traded) if traded else pd.Series([np.nan, np.nan])
    print(f"== folds 0-6: IC5 {np.mean(ics5):+.4f} | book5 day {s5.mean() * 100:+.3f} % SR/day {sr:+.4f} folds>0 "
          f"{pos}/{len(days)} | abstain book day {ab.mean() * 100:+.3f} % SR/day {ab.mean() / ab.std():+.4f} "
          f"folds>0 {sum(x.mean() > 0 for x in traded)}/{len(adays)} (folds that traded {len(traded)}) | "
          f"{_time.time() - t0:.0f} s")
    print("   profile: " + profile(np.concatenate([x for x, _ in preds]), pd.concat([y for _, y in preds]), 5, 1))
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "model": f"tokrl-{a.base}-{a.mode}",
           "target": "policy", "h": 5, "feats": "z", "loss": a.mode, "k": 1, "halflife": 0.0,
           "params": f"seed={a.seed} steps={a.steps} lr={a.lr} beta={a.beta}", "ic": round(np.mean(ics5), 5),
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
