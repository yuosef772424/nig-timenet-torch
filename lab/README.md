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
