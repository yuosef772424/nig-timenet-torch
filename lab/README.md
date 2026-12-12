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
