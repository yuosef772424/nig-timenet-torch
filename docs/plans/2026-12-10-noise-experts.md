# Plan: experts that do not share the loss (winner-takes-all with a noise expert), and experts per coin group

Written 2026-12-10 by the lead with the owner (partnership, `CLAUDE.md`). Model work: `docs/PHILOSOPHY.md` and
`docs/MODEL_DEV_PROTOCOL.md` apply. Each arm is pre-registered in
`docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md` before it trains.

## 1. Why

- **Crypto returns are mostly noise, and one loss shared equally lets the noise dominate.**
  - The adopted book (E5) earns only on the top / bottom 5 % of the decision margin.
  - The rank IC is small (+0.03 .. +0.05).
  - So most rows teach the model noise.
- **The noise is learned differently by each seed.** Round SE's six seeds:
  - the same mean (+0.124 .. +0.151 % a day);
  - drawdowns from 28 % to 56 %;
  - averaging four seeds gives Calmar 1.95.
- **XE (regime experts) did not test the owner's idea.**
  - Its router picked one expert per timestamp from the market's state, before the label was seen.
  - Every coin of a timestamp went to the same expert.
  - All experts then mixed into the same towers, so no expert had a prediction of its own.
  - Named cause (`docs/results/xe-regime-experts-001.md`): the experts could not separate the coins within a
    timestamp.
- **The owner's idea (2026-12-10):**
  - the loss is not shared equally;
  - several experts read the data differently;
  - on each row at most one expert takes the loss;
  - the aim is that the experts differ.
  - Refined together:
    - a capacity band instead of a leak of 5 % to the losers;
    - a noise expert that takes the rows no expert fits;
    - the experts differ by learning only, not by their inputs (owner: "learning only, for now").

## 2. Arms (one change each against the standard ensemble of Round SE)

The reference is the window-32 Y365 recipe at the seed count Round SE fixes (its "standard N"). Every arm is trained on
N seeds, read as an N-seed ensemble with E5 maker (combo, per capital), against the same ensemble of plain Y365.

| arm | change | code |
|---|---|---|
| XV | XE's fixed tercile router, but on the coin's own window (`window_stats`) instead of the market's | none (config) |
| WTA | 4 experts, each with its own prediction; the row's loss goes to the expert closest to the label, within a capacity band | new |
| WTAN | WTA plus a noise expert for the rows that no expert fits; never traded | new (a switch of WTA) |
| XL | experts per liquidity tier of the coin (trailing dollar volume, ranked within the timestamp) | new data column |

Order:
1. XV, as soon as Round SE has fixed N. It needs no code.
2. WTA and WTAN in parallel (two GPU jobs), as soon as the code passes its tests.
3. XL after them. It needs a raw dollar-volume column in the artifact (a rebuild from the feature store, about
   2 minutes) and a new regime input.

## 3. XV: experts per volatility state of the coin (the owner's second idea, the volatility half)

- Presets `relative, branched, tail4, fixed3`, with `regime.kind window_stats`, `regime.vol_bars 8` and
  `regime.channels [5]`.
  - This is XE without the `market` preset: one change.
  - Each row goes to the expert of its own coin's recent-volatility tercile (edges fitted on TRAIN rows), and only
    that expert gets the row's gradient.
- What it answers: does routing by the coin's own state fix XE's named cause?
- Read, besides the book:
  - the share of each coin's rows per expert (does BTC sit in the calm expert most of the time?);
  - the per-expert E5 legs.

## 4. WTA / WTAN design

### 4.1 Model
- The trunk, stem and towers are unchanged, and so is the trunk's own objective (O-9, "difficulty"). Nothing in this
  arm sends a gradient to the trunk that the plain recipe does not.
- `experts.mode: "wta"` (new; the default `"mix"` is today's ExpertBlock):
  - K = 4 routed experts (StackedMLP, as today).
  - Expert e gives `h_e = h + proj(expert_e(h))`.
  - The decision tower and the mean tower run on each `h_e` (B, K, ...), so every expert has its own decision
    logits and its own path-return mean. The tower weights are shared and the experts differ; this keeps the
    parameter count close to XE's.
  - WTAN adds a fifth expert, the noise expert, with the same parts. Its outputs train like any expert's, and the
    book never reads them.
- A gate (`Linear(h.detach() -> K [+1])`) predicts the assignment from the inputs only.
  - Its cross-entropy against the assignment is its only loss.
  - It does not train the trunk (detached input).

### 4.2 Assignment (per batch, no gradient)
- **The fit of row i to expert e:**
  - the squared error of expert e's mean on the 5-bar path label (`path_close` bar 5, the label the payoff uses);
  - divided by that expert's running median squared error (EMA over batches), so that an expert that learned a
    noisy region is not always "far".
  - The 5-bar path label is quieter than one bar (owner and lead agreed).
- **Capacity band.** Each real expert takes between `cap_min` = 10 % and `cap_max` = 40 % of the batch's real rows.
  - The assignment maximises the total fit under the band: a few Sinkhorn iterations on -fit with the band as
    marginals, then the argmax per row. Greedy is the fallback, and both are tested on toy cases.
  - The band replaces the 5 % leak: no expert can die, and none is forced to an exact equal share.
- **Noise (WTAN).**
  - A row goes to the noise expert when its best normalised fit is above `noise_q`, the running 90 % quantile of
    the winners' normalised fits.
  - The noise share is capped at `noise_max` = 30 %, so the noise expert cannot swallow everything.
  - These rows train the noise expert only.
- **The loss.** Each row's own objective terms (NIG mean, payoff, and so on, as in the plain recipe) are computed on
  its assigned expert's outputs only. The other experts get exactly zero from that row.

### 4.3 Inference and the book
- The decision margin is the gate-weighted margin over the real experts (gate probabilities renormalised without the
  noise expert).
- Printed, not judged:
  - the margin of the gate's argmax expert;
  - a book that skips rows whose gate puts more than 0.5 on the noise expert (WTAN).

### 4.4 Readings (rule C7, read before the book)
1. **Gate accuracy against the assignment on TEST, against chance (the largest share).** If the gate is at chance,
   the experts' differences are not usable at inference; the book's result is then noise, and this is the named
   cause.
2. **Shares per expert and per fold** (the band holds), and the noise share (WTAN).
3. **What each expert took:**
   - the row's volatility tercile;
   - the sign of the label;
   - the coin;
   - the fold.
4. The per-expert E5 legs.
5. The ensemble E5 maker book against the plain ensemble (the pre-registered rule).

### 4.5 Code (each module changed gets its card, rule B7)
- `model/modular/settings.py`: `ExpertsSettings.mode` ("mix" | "wta"), `n_noise` (0 | 1), `cap_min`, `cap_max`,
  `noise_q`, `noise_max`, `fit_ema`.
- `model/modular/experts.py`: `WTAExperts` (the K + n_noise expert states) and `assign_wta` (normalised fit,
  Sinkhorn under the band, the noise rule; a pure function).
- `model/modular/assembly.py`: the towers run per expert when `mode == "wta"`, and the outputs gain an expert axis.
  The default outputs (what the book reads) are the gate-weighted real-expert outputs, so the readers and the rolling
  job need no change.
- `trainer/objectives.py`: a `wta` wrapper that computes each term per expert and keeps each row's assigned expert's
  value, plus the gate's cross-entropy as its own term.
- Tests (`tests/model/modular/`):
  - the assignment respects the band and the noise cap on random fits;
  - the gradient of a row reaches only its assigned expert (autograd check);
  - the gate's loss does not reach the trunk;
  - mode "mix" is bit-identical to today;
  - a toy panel with two hidden regimes, where WTA's experts separate them and the gate beats chance.

### 4.6 Risks
- **The experts specialise on noise.** The gate is then at chance (reading 1). The noise expert is the guard.
- **Fewer rows per expert** (10-40 % each) means more variance per expert. The ensemble over seeds is the guard.
- **Sinkhorn on a batch of 512 cross-section rows**: per-batch shares are noisy, and the band is enforced per batch.
  This is acceptable; it is printed per fold.

## 5. XL: experts per liquidity tier (the owner's second idea, the market-cap half)

- **No market cap in our data.** The trailing 30-day dollar volume (close x volume) is its proxy, and is computed
  from the raw candles in the feature store.
- **The window features cannot carry it.** Y365 scales the volume by the coin's own year, so the level across coins
  is lost.
- **So:**
  - a new raw column `LOG_DVOL_30D` in the artifact;
  - a new regime input `liquidity_rank` (the column's rank within the timestamp, causal);
  - `fixed_regime` terciles on it.
- **A static coin -> tier map is not used.** A router may not read a coin id (`ROUTER_READS`). A rank recomputed at
  each timestamp also lets a coin change tier.
- **Caveat on the 23 coins.** The top tier is 7-8 coins (BTC, ETH, ...). If XL helps, the test that counts is the wide
  universe (100 coins), where tiers have room.

## 6. Open with the owner
- After WTA: should the experts also differ by their inputs (for example the last 8 bars against all 32)? This is
  deferred by the owner's choice.
- K = 4 is the lead's choice (XE had 3, and 4 leaves room for the band). It can change on evidence from reading 3.
