# Lab: a small, fast sandbox beside the model (owner 2026-12-12)

The owner asked for a round away from the main model: simple new models and a simple trainer, to try several training
methods, targets and models quickly, without the code's commitments. This folder is that: three files, no import
from the package, no gates, no cards.

- `data.py`: the 23 coins' 1 h candles (Drive feature store) -> 4 h bars -> causal features (returns 1-6 bars,
  momentum 6/18/42/180, ranges, NATR, volume z, distance to highs / lows, candle shape, their cross-sectional ranks,
  market and BTC momentum) and forward targets at 1 / 5 / 20 bars. Cached at `/content/lab_cache/panel.parquet`.
- `models.py`: ridge; LightGBM (regression, binary, or lambdarank by timestamp); an MLP trained on whole timestamps
  with loss mse / huber / ic / listnet / bce, optional recency weights.
- `run.py`: walk-forward over the same seven TEST windows as the WD folds 0-6; prints rank IC and an E5-like book
  (long top-k, short bottom-k, h-bar hold, maker); appends every trial to `trials.csv`.

Two rules, both from today's readings, and the only ones here:
1. **Every trial is counted** (`trials.csv`): Round PBO showed that the best of many looks gives back a third of its
   lead; the count is what the deflated Sharpe needs.
2. **Fold 7 and the sealed period are held out.** They are the only data the 2026 break is in. `--holdout` prints fold
   7; use it only for a candidate whose check is written in PREREGISTERED.md first.

Run on Colab (CPU is enough for ridge / LightGBM; the MLP takes `--param device=cuda` if a GPU is free):
`. /content/nig_env.sh && python lab/run.py --model lgbm --target rank --h 5`

## First sweep (written before it ran, 2026-12-12): what the lab can find on folds 0-6
h = 5, k = 1, all features, one seed. Baselines: `rule` MOM (m6) and REV (-r1). Then ridge / LightGBM / MLP over the
targets (rank, ret, vol, sign) and losses (mse, ic, listnet, bce, lambdarank), plus h 1 / 20 and recency weights
(half-life 180 days, the owner's recency idea). Reference from the main model: E5 maker on the WD draw, SR / day about
+0.07 (a different book: it trades only when the margin's sign agrees). A sweep line that clearly beats MOM and the
E5 level on folds 0-6 is a candidate; its fold-7 check is pre-registered before `--holdout` runs.

## TOKLM (written before it ran, 2026-12-12): the DeepSeek-V3 / R1 architecture as a language model on our bars
The owner's idea: take the R1 model's code as it is, change only its settings (6 layers, 5 experts), turn our data into
tokens by cutting it into 1000 parts, and train it here as if it read words. `toklm.py`: transformers'
`DeepseekV3ForCausalLM` (code untouched; config: 6 layers, hidden 256, MLA attention, 5 routed experts + 1 shared,
top-2, first layer dense as in R1), random weights; token = a coin's 4 h log return in one of 1000 TRAIN-quantile bins;
sentences of 128 bars from the 23 coins at four hour phases; next-token cross entropy; DeepSeek-V3's loss-free balance
bias update in the training loop (the paper's recipe; transformers never updates that buffer); AdamW 3e-4, up to 4000
steps of 128 sentences, best of the validation loss on the last 90 days before each fold's embargo.
- **Arms (one difference):** TOKLM (the experts) and TOKLM-DENSE (every layer dense, config only), seed 0, folds 0-6.
- **Score:** the expected next return under the predicted distribution (bin medians); the lab's book at h = 5, k = 1.
- **Candidate** (the First sweep's rule): SR / day above the E5 level (0.07) and LightGBM rank (0.087) with folds > 0
  >= 5 / 7, AND the profile is not the momentum bet (top-decile momentum share of longs below MOM's). Fold 7 only by a
  later pre-registered check.
- **What it learned, printed:** the validation loss against the uniform 6.908 nats (the bins are quantiles, so a model
  that knows nothing scores 6.908); the rank correlation of its predicted spread with the realised |next return| (the
  lead's expectation: it learns volatility clustering first, a positive correlation, while the mean's IC stays near 0);
  the experts' load (busiest / idlest share per MoE layer).
- **The lead's expectation, written before:** the loss falls below uniform through the spread, not the mean; the book
  near 0. The experts arm equal to the dense arm within noise.

## TOKLM-V3 (written before it ran, 2026-12-12): MTP and DeepSeek-V3's own training recipe
The owner: add MTP to the DeepSeek model and make the training as close as possible to the original's. `toklm_v3.py`
(the module docstring lists every element and every difference): MTP depth 1 built from the model's own decoder layer
and norms, lambda 0.3 -> 0.1; loss-free balance (gamma 0.001 -> 0) plus the sequence-wise balance loss (alpha 1e-4);
AdamW (0.9, 0.95), wd 0.1, clip 1.0, init std 0.006; ONE pass over deduplicated data (phase 0 only), no early stopping;
batch ramp and the V3 learning-rate shape in fractions of the tokens; peak lr and batch from DeepSeek's scaling laws;
the 120 coins of the feature store as training text (the book stays the panel's 23 coins).
- **Arms (one difference each, seed 0, folds 0-6, in parallel):** V3 (owner's shape, width 256, MTP); V3-NOMTP (the
  same, lambda 0: the answer to "does MTP add anything"); V3-SCALE (the same as V3 at the width DeepSeek's
  compute-optimal allocation picks for the fold's token count: the answer to "is the model too big for the data").
- **Score and candidate rule:** as TOKLM (the main head's expected next return, the h = 5, k = 1 book; candidate =
  SR / day above 0.087 with folds > 0 >= 5 / 7 and a profile that is not the momentum bet). The MTP 2-step book is
  printed and counts for nothing.
- **What it learned, printed:** the out-of-sample next-token cross entropy on the test bars against the uniform 6.908,
  the spread's correlation with |next return|, the experts' load, the training curve.
- **The lead's expectation, written before:** a fold holds about 0.3-1.3 M training tokens, so one pass is about 50-200
  steps at the scaling law's peak lr (about 5e-3, extrapolated far below the laws' fitted range): V3 and V3-NOMTP end
  near the uniform loss (little learned, no memorising), V3-SCALE (a model of tens of thousands of parameters) learns
  the volatility like TOKLM's best checkpoint; no arm reaches the candidate bar. MTP's effect is within noise.

## TOKNORM (written before it ran, 2026-12-12): the 80 k DeepSeek model on logret_std tokens
The owner: run the 80 k DeepSeek model (V3-SCALE) with the logret_std normalisation. Our logret_std is the log return
standardised with TRAIN statistics; pooled over coins it is a monotone map and leaves the quantile tokens EXACTLY as
they were, so it is applied per coin (`toklm_v3.py --norm`):
- **TOKNORM-COIN** (`--norm coin`, the owner's): z = (r - mean_c) / std_c with each coin's TRAIN mean and std (a coin
  with < 500 train returns: the pooled ones), then the 1000 quantile tokens of z.
- **TOKNORM-TRAIL** (`--norm trail`, the lead's): z = r / the coin's std over its previous 180 bars (causal, follows the
  volatility regime, no mean removed).
Everything else is V3-SCALE (width from DeepSeek's law, MTP, the V3 recipe, 120 coins, seed 0, folds 0-6), so each
arm differs from V3-SCALE in the token normalisation only.
- **Score:** the expected z times the row's scale (the model's expected deviation from the coin's mean, in return
  units; adding the coin's train mean back would make the book a fixed bet on the coins that rose most in training).
  Printed, counted for nothing: the ranking by z itself and by the full expected return (mean added).
- **Candidate rule:** as TOKLM (SR / day >= 0.087, folds > 0 >= 5 / 7, profile not the momentum bet). Reference:
  V3-SCALE SR -0.002, IC5 +0.037 (7 / 7 folds > 0).
- **The lead's expectation, written before:** COIN changes little (a coin's train std is one number for years: the
  tokens of a calm year and a wild year of the same coin still differ by the regime); TRAIL removes the volatility the
  models learned so far, so its loss falls less below uniform and its spread correlation drops toward 0, and any IC
  left is direction; neither reaches the bar.

## TOKDEPTH (written before it ran, 2026-12-12): the owner's 12-layer small model against the 6-layer one
The owner: try an 8 k model with 12 layers to measure the difference. In R1's structure 8 k active parameters at 12
layers is out of reach: each layer has a fixed cost (MLA projections, 5 + 1 experts, router), so the smallest width
the GPU kernels accept (16; width 8 would break the head sizes and the alignment that faulted at 12) gives 51.5 k at
12 layers and 27.6 k at 6. Arms (`toklm_v3.py --width 16 --layers 12|6`, MTP, V3 recipe, no normalisation, 120 coins,
seed 0, folds 0-6), read against V3-SCALE (width 32, 6 layers, 82.3 k, toklm-001):
- **D12 (width 16, 12 layers, 51.5 k)** - the owner's; **D6 (width 16, 6 layers, 27.6 k)** - the depth control: D12
  against D6 is the depth alone (same width); D6 against V3-SCALE is the width alone (same depth).
- **Candidate rule** as TOKLM (SR / day >= 0.087, folds > 0 >= 5 / 7, not the momentum bet). Printed: test CE,
  spread correlation, IC5, and the score's rank correlation with vol42 (`read_volcheck.py`), since toknorm-001 found
  the small arms' IC to be the low-volatility effect.
- **The lead's expectation, written before:** depth adds nothing at this data size (one pass of about 0.5-1.2 M tokens
  gives 280-500 steps; a deeper stack of 16-wide layers trains slower per step and learns the same volatility); the
  three arms within +-0.01 of IC5 and all near 0 SR.

## TOKPANEL (written before it ran, 2026-12-12): the old panel model's features in the DeepSeek LM
The owner: find the panel model's features in the old runs (it measured dispersion and others) and add them; then make
the model our own for crypto, from the models built before. The panel runs (FOREST_MAP F1: rank IC 0.086-0.107 on
every fold and seed) fed `cross_coin.RelativeInputs`: [own, own - market mean, (own - mean) / cross-sectional sd,
market mean] (the modular model already has it: preset `relative`). `toklm_panel.py`: a bar = five tokens summed
into the input (z = (r - mkt) / disp, r, dev = r - mkt, mkt, disp; each in its own 1000 TRAIN-quantile bins; z in
the model's own embed_tokens, the four others beside it: R1's code unchanged), the TARGET is the next bar's z (the
coin's next move against the others, the market residual of FOREST_MAP F2), the V3 recipe at width 32 (V3-SCALE).
- **Arms:** PANEL-ALL (the five tokens) and PANEL-Z (the z token alone: the control for the four extra inputs).
  PANEL-Z against V3-SCALE (toklm-001) is the relative target alone.
- **Score:** the expected next z. **Candidate rule** as TOKLM (SR / day >= 0.087, folds > 0 >= 5 / 7, not the
  momentum bet). Printed: the score's rank correlation with vol42 (the low-volatility effect of toknorm-001).
- **The lead's expectation, written before:** the relative target removes the market and most of the volatility from
  what is predicted, so the low-volatility correlation falls toward 0; PANEL-ALL above PANEL-Z in IC5 (the panel's
  inputs held its IC) but below the panel's 0.086 (one coin's sentence, a 4 h label, no rank term); no candidate.
- **Added before it ran (owner, 2026-12-12): D12W64** (`--width 64 --layers 12`, about 0.6 M active), the same
  recipe and rule; read against D12 (width 16) and V3-SCALE. The lead's expectation: within +-0.01 IC5 of D12 (the
  data, not the size, limits a single coin's return tokens).

## TOKH5 (written before it ran, 2026-12-12): PANEL-Z with the book's horizon as the target
The owner approved the lead's order (TOKH5, then reinforcement learning from the stronger base). tokdepth-panel-001
named the cause: the model predicts 1 bar, the book holds 5, and the bottom tail reverses inside the hold.
`toklm_h5.py`: PANEL-Z's inputs (one z token a bar) and recipe (width 32, V3, one pass, 120 coins, seed 0, folds 0-6);
the ONE difference is the target: at every position t the token of Z5_t = (next-5-bar return - the timestamp's mean
of it) / its cross-sectional sd, in its own 1000 TRAIN-quantile bins (a label whose bars end after the fold's train
end is ignored). Score: the expected Z5 at the last bar.
- **Candidate rule** as TOKLM (SR / day >= 0.087, folds > 0 >= 5 / 7, not the momentum bet). Read against PANEL-Z
  (IC1 +0.030, IC5 +0.039, SR -0.039, shorts -0.114 % a trade).
- **The lead's expectation, written before:** IC5 up (+0.05 to +0.07), IC1 down, the short leg's loss smaller; the
  SR near 0 to +0.05, below the bar. The reinforcement-learning step starts from whichever of PANEL-Z / TOKH5 has the
  higher IC5.

## TOKRL (written before it ran, 2026-12-12): reinforcement learning on the DeepSeek LM, R1's way
The owner asked whether RL applies to our model and approved the lead's proposal (TOKH5 first, then RL from the
stronger base): TOKH5 is refuted (tokh5-001), so the base is PANEL-Z (`lab_runs/tokpanel_z_w32_seed0`, each fold's
saved weights). `toklm_rl.py`: the policy IS the LM (no new head): P(long / flat / short) = its token mass in the
top / middle / bottom third of the next-z tokens; reward = a x the next-5-bar move against the timestamp's mean -
0.0004 x |a| (flat: 0); AdamW lr 1e-4, batch 512 contexts of the 120 training coins, 400 steps, KL to the base
(beta 0.04), the experts' balance frozen.
- **Arms (one difference):** RL-GRPO (R1's method: 8 sampled actions a context, group-normalised advantage) and
  RL-EXACT (the same expected reward computed exactly: the noise-free control, our main model's payoff loss).
- **Score and rule:** score = P(long) - P(short) in the h = 5, k = 1 book; candidate as TOKLM (SR / day >= 0.087,
  folds > 0 >= 5 / 7, not the momentum bet). Read against the base policy on the same folds (printed per fold).
  Printed, counted for nothing: the abstain book (trade only the coins whose most likely action is not flat).
- **The lead's expectation, written before:** both arms move the ranking little (IC5 within +-0.01 of the base) with a
  noisy reward of about 1 bp a context and 400 steps; GRPO no better than EXACT; the abstain book trades little; no
  candidate. A gain would show first in the short leg (learning to stay flat where the bottom tail reverses).
