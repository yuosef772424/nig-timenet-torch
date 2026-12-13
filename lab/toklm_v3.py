"""TOKLM-V3 (owner 2026-12-12): TOKLM with Multi-Token Prediction and the DeepSeek-V3 training recipe, as close to the
original as our data allows. The model code stays transformers' own (DeepseekV3ForCausalLM; the MTP module is built
from its own DeepseekV3DecoderLayer and RMSNorm, as in the released V3 checkpoint's layer 61: enorm, hnorm, eh_proj,
one MoE decoder layer, its own final norm, the main model's embedding and output head shared).

The recipe (DeepSeek-V3 technical report, sections 2.1-2.2 and 4.2; DeepSeek LLM report, section 3 for the sizes):
- MTP depth D = 1: from the main model's last hidden state (before its final norm) at position i and the embedding of
  token i+1, predict token i+2; loss = L_main + lambda * L_mtp, lambda 0.3 for the first 10 / 14.8 of the tokens, 0.1
  after. At evaluation the MTP module is dropped (as V3 does), its 2-step forecast only printed.
- Balance: the auxiliary-loss-free bias update (gamma 0.001, set to 0 for the last 0.5 / 14.8 of the tokens) plus the
  sequence-wise balance loss (alpha 0.0001).
- AdamW beta (0.9, 0.95), weight decay 0.1, gradient clip 1.0, init std 0.006, no dropout.
- One pass over deduplicated data (phase 0 only: the other hour phases are near-duplicate aggregations; no epoch
  repeats, no early stopping: the final weights are used), sequences cut without overlap; the batch ramps from 20 %
  to 100 % over the first 469 / 14800 of the tokens; the learning rate: linear warmup, constant to 10 / 14.8 of the
  tokens, cosine down to 10 % of the peak by 14.3 / 14.8, 10 % for the next 0.333 / 14.8, then 3.3 %
  (7.3e-6 / 2.2e-4) to the end.
- Peak learning rate and batch from DeepSeek's scaling laws (DeepSeek LLM eq. 1): eta = 0.3118 C^-0.125,
  B (tokens) = 0.2920 C^0.3271, C = M D, M = non-embedding FLOPs a token (6 x activated non-embedding parameters +
  12 n_layer d l_seq), D = the fold's training tokens. The laws were fitted at 1e17-3e20 FLOPs; ours is far below.
- ``--width scaling``: the hidden size DeepSeek's compute-optimal allocation picks for the fold's D
  (M_opt = 0.1715 C^0.5243 with D = 5.8316 C^0.4757), the six layers and five experts kept.
What differs and why: the size (6 layers, owner), the data (120 coins' 4 h returns, 1000 tokens, about 1e6 tokens a
fold against 14.8e12), FP8 and the parallelism (engineering of the large scale), the long-context and RL stages (text).
Usage: python lab/toklm_v3.py [--no-mtp] [--width 256|scaling] [--norm none|coin|trail] [--seed 0] [--note text]"""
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
from data import RAW, build  # noqa: E402
from run import EMBARGO, TRIALS, book_days, profile, rank_ic, windows  # noqa: E402
from toklm import BAR, Balance, V, phase_returns, series, tokenise  # noqa: E402

ALL_RAW = os.path.dirname(RAW)                     # the feature store's raw_1h: all eight category folders
PHASES_ALL = "/content/lab_cache/phases_all.parquet"
RUNS = "/content/drive/MyDrive/crypto/nig_timenet_runs/lab_runs"   # weights, predictions, curves of every fold
TOK_TOTAL = 14.8e12                                 # V3's pre-training tokens: the schedule is in fractions of it
F_CONST, F_COSINE, F_TAIL1 = 10e12 / TOK_TOTAL, 14.3e12 / TOK_TOTAL, (14.3e12 + 333e9) / TOK_TOTAL
F_BATCH = 469e9 / TOK_TOTAL


def normalise(ph: pd.DataFrame, mode: str, train_end) -> pd.DataFrame:
    """The owner's logret_std for tokens (2026-12-12). Pooled train standardisation leaves quantile tokens unchanged
    (a monotone map), so it is applied per coin: ``coin`` = (r - mean_c) / std_c with each coin's TRAIN statistics
    (bars up to ``train_end``; a coin with fewer than 500 train returns uses the pooled ones); ``trail`` = r / the
    coin's std over its previous 180 bars (causal, time-varying). Adds ``scale`` / ``shift`` to map a z back."""
    out = ph.copy()
    if mode == "none":
        out["scale"], out["shift"] = 1.0, 0.0
        return out
    if mode == "coin":
        tr = out[(out["time"] <= train_end) & out["r"].notna()]
        pooled = (tr["r"].mean(), tr["r"].std())
        st = tr.groupby("coin")["r"].agg(["mean", "std", "count"])
        st.loc[st["count"] < 500, ["mean", "std"]] = pooled
        out["shift"] = out["coin"].map(st["mean"]).fillna(pooled[0])
        out["scale"] = out["coin"].map(st["std"]).fillna(pooled[1])
    elif mode == "trail":
        out = out.sort_values(["coin", "off", "time"])
        out["shift"] = 0.0
        out["scale"] = out.groupby(["coin", "off"])["r"].transform(
            lambda s: s.shift(1).rolling(180, min_periods=60).std())
    else:
        raise ValueError(mode)
    out["r"] = (out["r"] - out["shift"]) / out["scale"]
    return out


def config(width: int, layers: int = 6):
    """Owner's shape (6 layers, 5 routed + 1 shared experts, top 2, first layer dense) at hidden ``width``; the MLA
    sizes scale with it (256 gives TOKLM's sizes). Every size is a multiple of 16 (8 for the rope part): a q_lora_rank
    of 12 at width 24 made a CUDA kernel fault with a misaligned address (Xid 13) and took the GPU's other processes
    down with it (2026-12-12)."""
    from transformers import DeepseekV3Config
    w = max(16, int(width) // 16 * 16)

    def r16(v):
        return max(16, int(v) // 16 * 16)
    heads = max(1, w // 32)
    return DeepseekV3Config(
        vocab_size=V, hidden_size=w, intermediate_size=2 * w, moe_intermediate_size=w, num_hidden_layers=int(layers),
        first_k_dense_replace=1, n_routed_experts=5, n_shared_experts=1, num_experts_per_tok=2, n_group=1,
        topk_group=1, num_attention_heads=heads, num_key_value_heads=heads, q_lora_rank=r16(w // 2),
        kv_lora_rank=r16(w // 4), qk_rope_head_dim=max(8, w // 32 * 2), qk_nope_head_dim=max(8, w // 32 * 2),
        v_head_dim=r16(w // 8), max_position_embeddings=512, initializer_range=0.006,
        pad_token_id=None, bos_token_id=None, eos_token_id=None)


class MTP(nn.Module):
    """One MTP module (V3 section 2.2, the released checkpoint's names): h' = eh_proj([enorm(Emb(t_{i+1})),
    hnorm(h_i)]), one decoder layer (MoE), its own norm, then the shared output head."""

    def __init__(self, cfg):
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3DecoderLayer, DeepseekV3RMSNorm
        super().__init__()
        d = cfg.hidden_size
        self.enorm, self.hnorm = DeepseekV3RMSNorm(d, cfg.rms_norm_eps), DeepseekV3RMSNorm(d, cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * d, d, bias=False)
        self.layer = DeepseekV3DecoderLayer(cfg, layer_idx=cfg.num_hidden_layers)
        self.norm = DeepseekV3RMSNorm(d, cfg.rms_norm_eps)

    def forward(self, lm, h0, nxt=None, e=None):
        """h0 (B, T, d): the main model's hidden states; nxt (B, T): the token after each of those positions (or ``e``,
        its input embedding, for inputs of several tokens a bar). Returns the logits of the token two steps after
        each position."""
        from transformers.masking_utils import create_causal_mask
        if e is None:
            e = lm.model.embed_tokens(nxt)
        h = self.eh_proj(torch.cat([self.enorm(e), self.hnorm(h0)], -1))
        pos = torch.arange(h.shape[1], device=h.device)[None]
        mask = create_causal_mask(config=lm.config, inputs_embeds=h, attention_mask=None, cache=None,
                                  position_ids=pos)
        h = self.layer(h, attention_mask=mask, position_ids=pos, position_embeddings=lm.model.rotary_emb(h, pos))
        return lm.lm_head(self.norm(h))


class Net(nn.Module):
    """The main model, the MTP module and the hooks that read what the recipe needs without changing the model: the
    last hidden state before the final norm, and every router's logits and choices (for the sequence-wise loss)."""

    def __init__(self, cfg, mtp: bool):
        from transformers import DeepseekV3ForCausalLM
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter
        super().__init__()
        self.lm = DeepseekV3ForCausalLM(cfg)
        self.mtp = MTP(cfg) if mtp else None
        if self.mtp is not None:
            self.mtp.apply(self.lm._init_weights)
        self._h0, self.routed = None, []
        self.lm.model.norm.register_forward_pre_hook(lambda m, a: setattr(self, "_h0", a[0]))
        for r in self.modules():
            if isinstance(r, DeepseekV3TopkRouter):
                r.register_forward_hook(lambda m, a, o: self.routed.append((o[0], o[2])) if m.training else None)

    def forward(self, x):
        self.routed = []
        logits = self.lm(input_ids=x).logits
        main = F.cross_entropy(logits[:, :-1].reshape(-1, V).float(), x[:, 1:].reshape(-1))
        if self.mtp is None:
            return main, None
        ml = self.mtp(self.lm, self._h0[:, :-2], x[:, 1:-1])                          # predicts x[:, 2:]
        return main, F.cross_entropy(ml.reshape(-1, V).float(), x[:, 2:].reshape(-1))


def seq_balance(routed, b: int, k: int, alpha: float = 1e-4) -> torch.Tensor:
    """V3's complementary sequence-wise balance loss, summed over the MoE layers: alpha sum_i f_i P_i per sequence."""
    out = 0.0
    for logits, idx in routed:
        n_e = logits.shape[-1]
        s = logits.float().sigmoid().view(b, -1, n_e)
        t = s.shape[1]
        p = (s / s.sum(-1, keepdim=True)).mean(1)                                    # (b, E)
        f = F.one_hot(idx.view(b, t, -1), n_e).sum((1, 2)).float() * n_e / (k * t)   # (b, E)
        out = out + alpha * (f * p).sum(-1).mean()
    return out


def lr_factor(f: float, warm: float) -> float:
    if f < warm:
        return (f + 1e-9) / warm
    if f < F_CONST:
        return 1.0
    if f < F_COSINE:
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (f - F_CONST) / (F_COSINE - F_CONST)))
    return 0.1 if f < F_TAIL1 else 7.3e-6 / 2.2e-4


def activated_nonembed(net: Net, cfg) -> float:
    n = sum(p.numel() for name, p in net.named_parameters() if "embed_tokens" not in name and "lm_head" not in name)
    routed = sum(p.numel() for name, p in net.named_parameters() if ".experts." in name)
    return n - routed * (cfg.n_routed_experts - cfg.num_experts_per_tok) / cfg.n_routed_experts


def scaling(d_tokens: float, n_act: float, cfg, ctx: int):
    m = 6 * n_act + 12 * cfg.num_hidden_layers * cfg.hidden_size * ctx
    c = m * d_tokens
    return 0.3118 * c ** -0.125, 0.2920 * c ** 0.3271, c


def scaling_width(d_tokens: float, ctx: int, mtp: bool) -> int:
    """The hidden size whose FLOPs a token are nearest DeepSeek's compute-optimal M for this D."""
    c = (d_tokens / 5.8316) ** (1 / 0.4757)
    m_opt = 0.1715 * c ** 0.5243
    best = None
    for w in range(32, 513, 16):
        cfg = config(w)
        net = Net(cfg, mtp)
        m = 6 * activated_nonembed(net, cfg) + 12 * cfg.num_hidden_layers * w * ctx
        if best is None or abs(math.log(m / m_opt)) < best[0]:
            best = (abs(math.log(m / m_opt)), w)
    return best[1]


def chunks(ser, ctx: int, train_end, rng) -> np.ndarray:
    """Every series cut into consecutive ctx-token sequences without overlap (a random first offset per series),
    sequences with a NaN token or ending after ``train_end`` dropped; shuffled."""
    out = []
    for t, tok in ser.values():
        o = int(rng.integers(0, ctx))
        n = (len(tok) - o) // ctx
        if n <= 0:
            continue
        s = np.arange(n) * ctx + o
        tt, cc = t[s + ctx - 1], tok[o:o + n * ctx].reshape(n, ctx)
        ok = (cc >= 0).all(1) & (tt <= np.datetime64(train_end))
        out.append(cc[ok])
    a = np.concatenate(out)
    return a[rng.permutation(len(a))]


def fit(ser, ctx, train_end, a, dev):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    data = chunks(ser, ctx, train_end, rng)
    d_tokens = float(data.size)
    width = scaling_width(d_tokens, ctx, not a.no_mtp) if a.width == "scaling" else int(a.width)
    cfg = config(width, a.layers)
    net = Net(cfg, not a.no_mtp).to(dev)
    bal = Balance(net)
    n_act = activated_nonembed(net, cfg)
    peak, b_tok, c = scaling(d_tokens, n_act, cfg, ctx)
    b_full = max(8, int(round(b_tok / ctx)))
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=0.1, betas=(0.9, 0.95))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    total = len(data)
    steps_est = total / b_full
    warm = max(10 / max(steps_est, 1), 0.0085) * 1.0
    seen, step, curve = 0, 0, []
    net.train()
    while seen < total:
        f = seen / total
        b = max(1, int(round(b_full * (0.2 + 0.8 * min(1.0, f / F_BATCH)))))
        x = torch.from_numpy(data[seen:seen + b]).to(dev)
        bb = x.shape[0]
        for g in opt.param_groups:
            g["lr"] = peak * lr_factor(f, warm)
        lam = 0.3 if f < F_CONST else 0.1
        bal.gamma = 1e-3 if f < F_COSINE else 0.0
        with torch.autocast(**amp):
            main, mtp = net(x)
            loss = main + (lam * mtp if mtp is not None else 0.0) + seq_balance(net.routed, bb, cfg.num_experts_per_tok)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        bal.step()
        seen += bb
        step += 1
        if step % max(1, int(steps_est // 8)) == 0 or seen >= total:
            curve.append((step, round(main.item(), 4), None if mtp is None else round(mtp.item(), 4)))
    info = (f"D {d_tokens / 1e6:.2f}M tokens, width {width}, active non-embed {n_act / 1e6:.2f}M, C {c:.2e}, "
            f"peak lr {peak:.2e}, batch {b_full} seqs, {step} steps")
    return net.eval(), info, curve, bal.load()


@torch.no_grad()
def score(net, ser, centres, te, ctx, dev):
    """Per (time, coin) of ``te``: the expected next return (main head), the spread, the 2-step expected return from
    the MTP module (when present) and the log-probability of the realised next token."""
    zero = int(np.argmin(np.abs(centres)))
    rows, ctxs, nxt = [], [], []
    for coin, g in te.groupby("coin"):
        t, tok = ser[(coin, 0)]
        tok = np.where(tok < 0, zero, tok)
        pos = np.searchsorted(t, g["time"].to_numpy())
        ok = (pos < len(t) - 1) & (pos >= ctx - 1)
        ok[ok] = t[pos[ok]] == g["time"].to_numpy()[ok]
        for i, p in zip(g.index[ok], pos[ok], strict=True):
            rows.append(i)
            ctxs.append(tok[p - ctx + 1:p + 1])
            nxt.append(tok[p + 1])
    c = torch.tensor(centres, dtype=torch.float32, device=dev)
    res = {"mu": [], "sd": [], "mu2": [], "lp": []}
    for i in range(0, len(ctxs), 1024):
        x = torch.from_numpy(np.stack(ctxs[i:i + 1024])).to(dev)
        y = torch.tensor(nxt[i:i + 1024], device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = net.lm(input_ids=x).logits[:, -1, :].float()
        p = F.softmax(logits, -1)
        m = p @ c
        res["mu"].append(m.cpu())
        res["sd"].append(((p @ c ** 2 - m ** 2).clamp_min(0).sqrt()).cpu())
        res["lp"].append(torch.log(p.gather(1, y[:, None]).squeeze(1) + 1e-12).cpu())
        if net.mtp is not None:      # V3's use at inference: the main head's token t+1, then the MTP module
            nx = torch.cat([x[:, 1:], p.argmax(-1, keepdim=True)], 1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                p2 = F.softmax(net.mtp(net.lm, net._h0, nx)[:, -1].float(), -1)
            res["mu2"].append((p2 @ c).cpu())
    out = pd.DataFrame({k: torch.cat(v).numpy() for k, v in res.items() if v}, index=rows)
    return out.reindex(te.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--width", default="256", help="hidden size, or 'scaling' (DeepSeek's compute-optimal size)")
    ap.add_argument("--layers", type=int, default=6, help="decoder layers of the main model (owner: 6; 12: depth)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--note", default="")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--max-folds", type=int, default=99)
    ap.add_argument("--out", default=None, help="run folder (default: RUNS/toklm_v3[_nomtp][_scale]_seed<seed>)")
    ap.add_argument("--norm", default="none", choices=["none", "coin", "trail"],
                    help="logret_std of the tokens: none, per-coin train std, or trailing 180-bar std")
    ap.add_argument("--phases", type=int, default=1, help="hour phases used for training (1 = deduplicated)")
    ap.add_argument("--raw-glob", default=f"{ALL_RAW}/*", help="category folders of 1 h candles (training data)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = _time.time()
    d = build()
    parts = [phase_returns(p, PHASES_ALL.replace("all", os.path.basename(p))) for p in sorted(glob.glob(a.raw_glob))]
    ph = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "coin", "off"])
    ph = ph[ph["off"] < a.phases]
    print(f"training coins {ph['coin'].nunique()} (book: the panel's {d['coin'].nunique()})", flush=True)
    size = "_scale" if a.width == "scaling" else ("" if a.width == "256" else f"_w{a.width}")
    name = (f"toklm_v3{'_nomtp' if a.no_mtp else ''}{size}{'' if a.layers == 6 else f'_L{a.layers}'}"
            f"{'' if a.norm == 'none' else '_' + a.norm}_seed{a.seed}")
    out = a.out or os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    print(f"run folder {out}", flush=True)
    days, ics, ics5, preds, extra = [], [], [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)[:a.max_folds]):
        train_end = lo - EMBARGO - BAR
        phn = normalise(ph, a.norm, train_end)
        edges, centres = tokenise(phn, train_end)
        ser = series(phn, edges)
        sc = phn[phn["off"] == 0].set_index(["time", "coin"])[["scale", "shift"]]
        t_fold = _time.time()
        net, info, curve, load = fit(ser, a.ctx, train_end, a, dev)
        secs = _time.time() - t_fold
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d["fwd5"].notna()]
        s = score(net, ser, centres, te, a.ctx, dev)
        if a.norm != "none":
            # z units -> return units by the row's scale only: the score is the model's expected deviation from the
            # coin's train mean (adding that mean back would make the book a fixed bet on the coins that rose most in
            # training, not a forecast); the full expected return (shift added) and the z itself are printed only
            m = sc.reindex(pd.MultiIndex.from_arrays([te["time"], te["coin"]])).to_numpy()
            s["mu_z"] = s["mu"]
            s["mu_full"] = s["mu"] * m[:, 0] + m[:, 1]
            for k in ("mu", "mu2"):
                if k in s:
                    s[k] = s[k] * m[:, 0]
            s["sd"] = s["sd"] * m[:, 0]
        p = s["mu"].to_numpy()
        ic1 = rank_ic(p, te["fwd1"].to_numpy(), te["time"].to_numpy())
        ic5 = rank_ic(p, te["fwd5"].to_numpy(), te["time"].to_numpy())
        vcorr = pd.Series(s["sd"].to_numpy()).corr(pd.Series(np.abs(te["fwd1"].to_numpy())), method="spearman")
        bd = book_days(p, te, 5, 1)
        ce = -np.nanmean(s["lp"].to_numpy())
        two = ""
        if "mu2" in s:
            p2 = (s["mu"] + s["mu2"]).to_numpy()
            b2 = book_days(p2, te, 5, 1)
            ic2 = rank_ic(p2, te["fwd5"].to_numpy(), te["time"].to_numpy())
            two = f" | 2-step IC5 {ic2:+.4f} SR {b2.mean() / b2.std():+.3f}"
            extra.append(b2)
        if "mu_z" in s:            # printed, counted for nothing: the ranking by the z itself and by the full return
            tt, y5 = te["time"].to_numpy(), te["fwd5"].to_numpy()
            bz, bf = book_days(s["mu_z"].to_numpy(), te, 5, 1), book_days(s["mu_full"].to_numpy(), te, 5, 1)
            two += (f" | z IC5 {rank_ic(s['mu_z'].to_numpy(), y5, tt):+.4f} SR {bz.mean() / bz.std():+.3f}"
                    f" | full IC5 {rank_ic(s['mu_full'].to_numpy(), y5, tt):+.4f} SR {bf.mean() / bf.std():+.3f}")
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} {info}\n     test CE {ce:.4f} (uniform {math.log(V):.3f}) | spread~|r1| {vcorr:+.3f}"
              f" | IC1 {ic1:+.4f} IC5 {ic5:+.4f} | book5 SR/day {bd.mean() / bd.std():+.3f}{two}"
              f" | load {load}", flush=True)
        print(f"     curve (step, main CE, MTP CE) {curve} | fit {secs:.0f} s", flush=True)
        fd = os.path.join(out, f"fold_{i}")
        os.makedirs(fd, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "config": net.lm.config.to_dict(), "mtp": net.mtp is not None,
                    "edges": edges, "centres": centres, "args": vars(a)}, os.path.join(fd, "model.pt"))
        s.assign(time=te["time"], coin=te["coin"]).to_parquet(os.path.join(fd, "preds.parquet"))
        with open(os.path.join(fd, "report.json"), "w") as fh:
            json.dump({"info": info, "curve": curve, "load": load, "fit_seconds": round(secs, 1),
                       "test_ce": float(ce), "ic1": ic1, "ic5": ic5, "spread_corr": float(vcorr),
                       "book5_sr_day": float(bd.mean() / bd.std()), "train_end": str(train_end),
                       "test": [str(lo), str(hi)]}, fh, indent=1)
        if i < 7:
            preds.append((p, te))
            days.append(bd)
            ics.append(ic1)
            ics5.append(ic5)
    s5 = pd.concat(days)
    sr, pos = s5.mean() / s5.std(), sum(x.mean() > 0 for x in days)
    tail = ""
    if extra:
        e = pd.concat(extra[:7])
        tail = f" | 2-step book SR/day {e.mean() / e.std():+.4f}"
    print(f"== folds 0-6: IC1 {np.mean(ics):+.4f} IC5 {np.mean(ics5):+.4f} | book5 day {s5.mean() * 100:+.3f} % "
          f"SR/day {sr:+.4f} folds>0 {pos}/{len(days)}{tail} | {_time.time() - t0:.0f} s")
    prof = profile(np.concatenate([x for x, _ in preds]), pd.concat([y for _, y in preds]), 5, 1)
    print("   profile: " + prof)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump({"ic1": float(np.mean(ics)), "ic5": float(np.mean(ics5)), "book5_day_pct": float(s5.mean() * 100),
                   "sr_day": float(sr), "folds_pos": int(pos), "profile": prof, "seconds": round(_time.time() - t0)},
                  fh, indent=1)
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"),
           "model": "toklm-v3" + ("" if not a.no_mtp else "-nomtp"), "target": "next-token", "h": 5,
           "feats": "r1 tokens 120 coins", "loss": "ce+mtp", "k": 1, "halflife": 0.0,
           "params": f"seed={a.seed} width={a.width} layers={a.layers} ctx={a.ctx} "
                     f"norm={a.norm}", "ic": round(np.mean(ics5), 5),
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
