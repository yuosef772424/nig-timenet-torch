"""TOKLM (owner 2026-12-12): the DeepSeek-V3 / R1 architecture as it is (transformers' DeepseekV3ForCausalLM, its code
untouched; only the config is set: 6 layers, 5 routed experts + 1 shared), trained from random weights as a language
model on our bars, as if they were words: each coin's 4 h log return becomes one of 1000 tokens (TRAIN-quantile bins,
each holding 0.1 % of the training returns), a coin's history is a sentence, the loss is the model's own next-token
cross entropy.

Training recipe from the DeepSeek-V3 paper (section 2.1.2), which lives in the training loop, not in the model: the
auxiliary-loss-free balance, i.e. after every step each router's ``e_score_correction_bias`` moves by ``gamma`` toward
the under-loaded experts (transformers keeps the buffer but never updates it).

Data: the 23 coins' 1 h candles -> 4 h bars at the four hour phases (0-3 h after the epoch grid: four times the
sentences, same information horizon); the book and its evaluation use phase 0, the panel's own bars.
Evaluation (lab rules, folds 0-6, fold 7 held out): at each test bar the last ``--ctx`` tokens of every coin give the
next-token distribution; score = its expected return (bin medians); rank IC against fwd1 / fwd5, the lab's book
(``run.book_days``, h = 5 and h = 1, k = 1), the profile, and what the model learned (its loss against the uniform
6.908 nats, the correlation of its predicted spread with the realised |next return|, the experts' load).
Usage: python lab/toklm.py [--dense] [--seed 0] [--steps 4000] [--note text]"""
import argparse
import csv
import glob
import math
import os
import sys
import time as _time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import RAW, build  # noqa: E402
from run import EMBARGO, TRIALS, book_days, profile, rank_ic, windows  # noqa: E402

V = 1000
PHASES = "/content/lab_cache/phases.parquet"
BAR = pd.Timedelta(hours=4)


def phase_returns(raw: str = RAW, cache: str = PHASES) -> pd.DataFrame:
    """Long frame (time, coin, off, r): 4 h log returns on a regular grid per coin and hour phase ``off`` (0-3); a bar
    with fewer than four 1 h candles is NaN, and so is the return after it."""
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    parts = []
    for p in sorted(glob.glob(f"{raw}/*USDT.parquet")):
        d = pd.read_parquet(p, columns=["timestamp", "close"])
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_localize(None)
        c1 = d.set_index("timestamp")["close"].sort_index()
        for off in range(4):
            g = c1.resample("4h", origin="epoch", offset=f"{off}h", label="left", closed="left")
            c = g.last().where(g.count() == 4)
            r = np.log(c).diff()
            parts.append(pd.DataFrame({"time": r.index + BAR, "coin": os.path.basename(p)[:-8], "off": off,
                                       "r": r.to_numpy()}))
    out = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    out.to_parquet(cache)
    return out


def config(dense: bool):
    from transformers import DeepseekV3Config
    return DeepseekV3Config(
        vocab_size=V, hidden_size=256, intermediate_size=512, moe_intermediate_size=256, num_hidden_layers=6,
        first_k_dense_replace=6 if dense else 1, n_routed_experts=5, n_shared_experts=1, num_experts_per_tok=2,
        n_group=1, topk_group=1, num_attention_heads=8, num_key_value_heads=8, q_lora_rank=128, kv_lora_rank=64,
        qk_rope_head_dim=16, qk_nope_head_dim=16, v_head_dim=32, max_position_embeddings=512,
        pad_token_id=None, bos_token_id=None, eos_token_id=None)


class Balance:
    """DeepSeek-V3's auxiliary-loss-free balance: count each router's chosen experts during the step, then move its
    ``e_score_correction_bias`` by gamma * sign(mean load - load)."""

    def __init__(self, model, gamma: float = 1e-3):
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter
        self.gamma, self.routers = gamma, [m for m in model.modules() if isinstance(m, DeepseekV3TopkRouter)]
        self.counts = [torch.zeros(r.num_experts, device=r.weight.device) for r in self.routers]
        self.total = [torch.zeros_like(c) for c in self.counts]
        for i, r in enumerate(self.routers):
            r.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(mod, inp, out):
            if mod.training:
                self.counts[i] += torch.bincount(out[2].flatten(), minlength=mod.num_experts).float()
        return f

    @torch.no_grad()
    def step(self):
        for r, c, t in zip(self.routers, self.counts, self.total, strict=True):
            r.e_score_correction_bias += self.gamma * torch.sign(c.mean() - c)
            t += c
            c.zero_()

    def load(self) -> str:
        """Each MoE layer's busiest and idlest expert's share of the routed tokens over the whole fit."""
        return " ".join(f"{(t.max() / t.sum()).item():.2f}/{(t.min() / t.sum()).item():.2f}" for t in self.total)


def tokenise(ph: pd.DataFrame, train_end: pd.Timestamp):
    """TRAIN-quantile edges (999 inner edges -> 1000 tokens) and each token's median return, from returns up to
    ``train_end``; returns (edges, centres)."""
    r = ph.loc[(ph["time"] <= train_end) & ph["r"].notna(), "r"].to_numpy()
    edges = np.quantile(r, np.linspace(0, 1, V + 1)[1:-1])
    tok = np.searchsorted(edges, r, side="right")
    med = pd.Series(r).groupby(tok).median()
    centres = np.interp(np.arange(V), med.index.to_numpy(), med.to_numpy())
    return edges, centres


def series(ph: pd.DataFrame, edges: np.ndarray):
    """{(coin, off): (times, tokens with -1 for NaN)} on each series' regular grid."""
    out = {}
    for (coin, off), g in ph.groupby(["coin", "off"], sort=True):
        g = g.sort_values("time")
        tok = np.searchsorted(edges, g["r"].to_numpy(), side="right")
        tok[g["r"].isna().to_numpy()] = -1
        out[(coin, off)] = (g["time"].to_numpy(), tok.astype(np.int64))
    return out


def starts(ser, ctx: int, lo: pd.Timestamp, hi: pd.Timestamp):
    """(series key index, start) of every window of ctx tokens with no NaN whose last bar closes in (lo, hi]."""
    keys, out = list(ser), []
    for k, key in enumerate(keys):
        t, tok = ser[key]
        bad = np.concatenate([[0], np.cumsum(tok < 0)])
        s = np.arange(len(tok) - ctx + 1)
        ok = (bad[s + ctx] - bad[s] == 0) & (t[s + ctx - 1] > np.datetime64(lo)) & (t[s + ctx - 1] <= np.datetime64(hi))
        out.append(np.stack([np.full(ok.sum(), k), s[ok]], 1))
    return keys, np.concatenate(out)


def batch(ser, keys, idx, ctx, dev):
    return torch.from_numpy(np.stack([ser[keys[k]][1][s:s + ctx] for k, s in idx])).to(dev)


def fit(ser, ctx, train_end, val_days, a, dev):
    """Random windows before the validation span; the validation loss on windows ending inside it every 250 steps;
    the best weights by that loss (patience 4 evaluations)."""
    from transformers import DeepseekV3ForCausalLM
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = DeepseekV3ForCausalLM(config(a.dense)).to(dev)
    bal = Balance(model) if not a.dense else None
    v0 = train_end - pd.Timedelta(days=val_days)
    keys, tr = starts(ser, ctx, pd.Timestamp("2000-01-01"), v0)
    _, va = starts(ser, ctx, v0 + pd.Timedelta(days=ctx // 6 + 1), train_end)       # contexts wholly in the val span
    va = va[rng.permutation(len(va))[:4096]]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    best, best_state, bad, hist = math.inf, None, 0, []
    for step in range(1, a.steps + 1):
        model.train()
        x = batch(ser, keys, tr[rng.integers(0, len(tr), a.batch)], ctx, dev)
        with torch.autocast(**amp):
            loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if bal:
            bal.step()
        if step % 250 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast(**amp):
                vl = np.mean([model(input_ids=(xb := batch(ser, keys, va[i:i + 512], ctx, dev)), labels=xb).loss.item()
                              for i in range(0, len(va), 512)])
            hist.append((step, round(loss.item(), 4), round(float(vl), 4)))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break
    model.load_state_dict(best_state)
    return model.eval(), best, hist, (bal.load() if bal else "dense"), len(tr)


@torch.no_grad()
def score(model, ser, centres, te, ctx, dev):
    """Expected next return and predicted spread for every (time, coin) of ``te`` from phase 0's last ctx tokens (a
    NaN token in the context becomes the token of a zero return)."""
    zero = int(np.argmin(np.abs(centres)))
    rows, ctxs = [], []
    for coin, g in te.groupby("coin"):
        t, tok = ser[(coin, 0)]
        tok = np.where(tok < 0, zero, tok)
        pos = np.searchsorted(t, g["time"].to_numpy())
        ok = (pos < len(t)) & (pos >= ctx - 1)
        ok[ok] = t[pos[ok]] == g["time"].to_numpy()[ok]
        for i, p in zip(g.index[ok], pos[ok], strict=True):
            rows.append(i)
            ctxs.append(tok[p - ctx + 1:p + 1])
    c = torch.tensor(centres, dtype=torch.float32, device=dev)
    mu, sd = [], []
    for i in range(0, len(ctxs), 1024):
        x = torch.from_numpy(np.stack(ctxs[i:i + 1024])).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(input_ids=x).logits[:, -1, :].float()
        p = F.softmax(logits, -1)
        m = p @ c
        mu.append(m.cpu())
        sd.append(((p @ c ** 2 - m ** 2).clamp_min(0).sqrt()).cpu())
    out = pd.DataFrame({"mu": torch.cat(mu).numpy(), "sd": torch.cat(sd).numpy()}, index=rows)
    return out.reindex(te.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true", help="control: every layer dense (config only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-days", type=int, default=90)
    ap.add_argument("--note", default="")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--max-folds", type=int, default=99, help="smoke: stop after this many folds")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = _time.time()
    d, ph = build(), phase_returns()
    days, days1, ics, ics5, preds = [], [], [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)[:a.max_folds]):
        train_end = lo - EMBARGO - BAR
        edges, centres = tokenise(ph, train_end)
        ser = series(ph, edges)
        model, vl, hist, load, n_tr = fit(ser, a.ctx, train_end, a.val_days, a, dev)
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d["fwd5"].notna()]
        s = score(model, ser, centres, te, a.ctx, dev)
        p = s["mu"].to_numpy()
        ic1 = rank_ic(p, te["fwd1"].to_numpy(), te["time"].to_numpy())
        ic5 = rank_ic(p, te["fwd5"].to_numpy(), te["time"].to_numpy())
        vcorr = pd.Series(s["sd"].to_numpy()).corr(pd.Series(np.abs(te["fwd1"].to_numpy())), method="spearman")
        bd, bd1 = book_days(p, te, 5, 1), book_days(p, te, 1, 1)
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} windows {n_tr} | stop step {hist[-1][0]} val loss {vl:.4f} (uniform {math.log(V):.3f})"
              f" | spread~|r1| {vcorr:+.3f} | IC1 {ic1:+.4f} IC5 {ic5:+.4f} | book5 SR/day {bd.mean() / bd.std():+.3f}"
              f" book1 SR/day {bd1.mean() / bd1.std():+.3f} | load {load}", flush=True)
        print(f"     curve {hist}", flush=True)
        if i < 7:
            preds.append((p, te))
            days.append(bd)
            days1.append(bd1)
            ics.append(ic1)
            ics5.append(ic5)
    s5, s1 = pd.concat(days), pd.concat(days1)
    sr, pos = s5.mean() / s5.std(), sum(x.mean() > 0 for x in days)
    print(f"== folds 0-6: IC1 {np.mean(ics):+.4f} IC5 {np.mean(ics5):+.4f} | book5 day {s5.mean() * 100:+.3f} % "
          f"SR/day {sr:+.4f} folds>0 {pos}/{len(days)} | book1 SR/day {s1.mean() / s1.std():+.4f} | "
          f"{_time.time() - t0:.0f} s")
    print("   profile: " + profile(np.concatenate([x for x, _ in preds]), pd.concat([y for _, y in preds]), 5, 1))
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "model": "toklm-dense" if a.dense else "toklm",
           "target": "next-token", "h": 5, "feats": "r1 tokens", "loss": "ce", "k": 1, "halflife": 0.0,
           "params": f"seed={a.seed} ctx={a.ctx} steps={a.steps} lr={a.lr}", "ic": round(np.mean(ics5), 5),
           "day_pct": round(s5.mean() * 100, 4), "sr_day": round(sr, 4), "folds_pos": pos, "holdout": a.holdout,
           "note": a.note}
    new = not os.path.exists(TRIALS)
    with open(TRIALS, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


if __name__ == "__main__":
    main()
