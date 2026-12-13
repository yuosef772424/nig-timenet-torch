# TOKLM: the DeepSeek-V3 / R1 architecture as a language model on 1000 return tokens learns volatility, not direction; MTP adds nothing; the model DeepSeek's own scaling law sizes for our data (80 k parameters) learns best but its rank IC does not become a book

Pre-registration: `lab/README.md`, "TOKLM" and "TOKLM-V3" (both written before the runs).
Status: FINAL. No arm is a candidate (bar: SR / day >= 0.087 with folds > 0 >= 5 / 7).

Runs: `lab/toklm.py` (TOKLM: transformers' `DeepseekV3ForCausalLM` unchanged, 6 layers, 5 routed + 1 shared experts,
random windows of 128 bars from the 23 coins at four hour phases, best of the validation loss),
`lab/toklm_v3.py` (TOKLM-V3: MTP depth 1 from the model's own decoder layer, the V3 recipe: loss-free + sequence-wise
balance, one pass over deduplicated data, no early stopping, the V3 learning-rate and batch shapes, peak lr and batch
from DeepSeek's scaling laws, the 120 feature-store coins as training text). Score: the expected next 4 h return under
the predicted 1000-bin distribution; book: the lab's h = 5, k = 1 book on the 23 panel coins. Seed 0, folds 0-6.
Logs: `$D/logs_lab/toklm*.txt`, `read_toklm.txt`; weights, predictions and per-fold reports of the three V3 arms in
`$D/lab_runs/toklm_v3*_seed0/` (TOKLM v1 saved no weights: the lab saved nothing until the owner asked, fixed before
the V3 arm ran). Two GPU incidents, neither in the numbers: a q_lora_rank of 12 in the small arm faulted a CUDA kernel
(Xid 13) and the driver killed the neighbouring processes (Xid 109); sizes are now multiples of 16 and the killed arms
were rerun from the start (the dense rerun reproduced its earlier folds to the last digit).

## Pre-registered rules
| arm | params (active non-embedding) | folds 0-6 SR / day | folds > 0 | IC1 | IC5 | verdict |
|---|---|---|---|---|---|---|
| TOKLM experts (v1) | 7.9 M total | -0.011 | 4 / 7 | -0.003 | -0.003 | no |
| TOKLM dense (v1) | | -0.045 | 1 / 7 | +0.005 | -0.001 | no |
| V3 (MTP) | 5.31 M | -0.035 | 3 / 7 | +0.000 | +0.006 | no |
| V3-NOMTP | 4.41 M | -0.036 | 2 / 7 | +0.003 | +0.000 | no |
| V3-SCALE (width 32) | 0.08 M | -0.002 | 3 / 7 | +0.020 | **+0.037** | no |
MTP's 2-step book (counted for nothing): V3 -0.038, V3-SCALE +0.000.

## What the model learned
- **Volatility, every arm, every fold.** The predicted spread's rank correlation with the realised |next return| is
  +0.06 to +0.41 (mostly +0.25 to +0.40): a big move follows a big move. The loss falls below the uniform 6.908 nats
  through this alone (v1 validation 6.80-6.88; V3 test 6.67-6.88; V3-SCALE test 6.65-6.81).
- **No direction in the large arms.** IC5 within +-0.04 in every fold of the four large arms.
- **A small, steady rank IC in the small arm** (later reading, toknorm-001: it is mostly the low-volatility effect,
  the score's rank correlation with vol42 is -0.49). V3-SCALE's IC5 is positive in all 7 folds (+0.062, +0.008, +0.083,
  +0.023, +0.008, +0.029, +0.045), from return tokens alone (LightGBM on 40 features: 0.080).
- **Memorising when data repeats.** TOKLM v1's best validation loss was at step 250 of 1250 in every fold; by step
  1250 the training loss was 3.4-5.8 and the validation loss 7.4-8.6. One pass without repeats (V3) removed it.
- **The model size DeepSeek's law picks is the better one.** At about 0.5-1.2 M tokens a fold, the compute-optimal
  allocation (M_opt = 0.1715 C^0.5243 with D = 5.8316 C^0.4757) picks width 32 (80 k active parameters); it reached
  the lowest test loss of the three V3 arms on 6 of 7 folds and the only steady IC.

## Where it is right and where it fails
| fold | V3 test CE / IC5 / SR | V3-NOMTP | V3-SCALE |
|---|---|---|---|
| 0 | 6.808 / +0.018 / +0.058 | 6.806 / -0.015 / -0.138 | 6.750 / +0.062 / +0.097 |
| 1 | 6.671 / +0.016 / -0.174 | 6.763 / +0.008 / -0.014 | 6.653 / +0.008 / -0.207 |
| 2 | 6.884 / -0.012 / -0.116 | 6.815 / +0.011 / -0.055 | 6.766 / +0.083 / +0.110 |
| 3 | 6.836 / -0.003 / +0.020 | 6.836 / -0.005 / +0.012 | 6.783 / +0.023 / -0.018 |
| 4 | 6.808 / +0.006 / -0.014 | 6.797 / +0.037 / +0.054 | 6.805 / +0.008 / -0.008 |
| 5 | 6.796 / -0.011 / +0.026 | 6.827 / -0.019 / -0.094 | 6.767 / +0.029 / +0.024 |
| 6 | 6.755 / +0.027 / -0.115 | 6.810 / -0.016 / -0.026 | 6.725 / +0.045 / -0.049 |

## The samples it failed on
Pooled folds 0-6, mean centred 5-bar return by prediction decile (bottom -> top), from the saved predictions:
V3-SCALE +0.013 +0.019 -0.016 -0.034 +0.026 -0.024 -0.003 -0.015 -0.012 +0.043; V3 +0.015 +0.032 -0.011 +0.007
+0.002 -0.000 -0.016 -0.015 -0.011 +0.001. No decile shape: the small arm's IC5 is spread thinly and both tails are
positive (its score's extremes are the volatile coins, whose centred 5-bar return is slightly positive on average),
so a top-minus-bottom book earns nothing (k 1 / 3 / 5: -0.002 / -0.027 / -0.044).

## Bias
None by side: the long share of the summed P&L is 0.50-0.85 on sums near zero; the longs are in the top momentum
decile 22-29 % of the time (not the momentum bet).

## Selective use
Not tried beyond k 1 / 3 / 5 (all negative for every arm); a selection rule on a signal this thin would be fitted to
the folds.

## Why it failed
One named cause: **a single coin's own return history, tokenised, carries the volatility and almost no cross-sectional
direction.** Every arm learned the spread and none learned which coin beats the others: the token stream has no
cross-section (each sentence is one coin alone) and no features other than the return. The DeepSeek recipe made the
learning honest (no memorising, the right size) but cannot add information the input lacks. Evidence: the spread
correlations above in all 35 arm-folds; the large arms' IC5 around zero; the small arm's thin, tail-less IC.

## Next hypotheses
1. **TOKCROSS:** one sentence = one timestamp's 23 coins (the cross-section as the context), or a coin's sentence
   interleaved with the market's tokens, so the model sees relative moves; V3-SCALE recipe, one difference.
2. **TOKFEAT:** a token per bar that joins return, range and volume bins (an embedding bag over three 1000-bin
   tables): the owner preferred R1's code unchanged, so this needs the owner's yes.
3. **TOKCTX:** context 64 / 256 bars instead of 128 (the owner's question of 2026-12-12), V3-SCALE recipe.
4. **TOKVOL:** use what the model does learn: its predicted spread as a size / risk input to a book that has a
   direction from elsewhere (E5 or the lab's C1), judged on the sealed period.
