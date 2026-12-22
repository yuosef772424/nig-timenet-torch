# Round DIRECT (2026-12-22): the design repaired after the blind audit, and how deep it should be

Owner 2026-12-22: repair the faults the auditor found; the trunk may be removed, joined to the loss or redesigned, "we want the more
correct structure, not the execution of my wishes"; measure the depth (number of layers) that fits the task and its difficulty.
Source: `docs/audit/2026-12-22-blind-audit/REPORT.md`. Written before any number of part 2 or 3 was computed; one run of part 1
(depth 1, seed 0) had been started and not read.

## The repair (options and a preset; every old default is unchanged, the deployed model is untouched)
| fault | repair |
|---|---|
| the traded head is paid for the market; the "relative" label keeps the market | `relative: "scaled"`: risk weight first, demean after (labels and payoff) |
| the epoch is chosen on heads that are not traded | one score is trained, selected and traded: the close mean on the 5-bar move, `val_rank_ic_close_path`; no decision head |
| the trunk gets no direction gradient and drops the order of the bars | preset `direct`: the towers read the whole 32-bar window in order (`skip_mlp`: a linear path beside an mlp); the trunk is a flat mlp and only the volatility model |

Why not simply join the transformer to the direction loss: the auditor did, and the old planted signal stayed unread (0.06 and 0.12
against 0.41 for a ridge). Its readout keeps the last token and the mean, which loses when a thing happened.

## Part 1: known answers (CPU, planted signals of known strength on real candles, one fold)
Bed L, linear: the auditor's three signals (last bar, 12 bars back, last return). Bed N, not linear: the sign of the 12-bars-back signal
times the last-bar signal, same strength; a linear reading of the window cannot see it. Depth 0 (linear), 1, 2, 4 of the direction
towers, width 64; seeds 0 and 1. Judged by the rank correlation of the traded score with the planted signal on the test bars.
- **The repair works** if depth 1 on bed L reaches at least 0.60 on both seeds (old design: 0.43 and 0.46; the auditor's best: 0.63).
- **Depth helps where it should** if some depth >= 1 is above depth 0 on bed N on both seeds by more than 0.05.

## Part 2: is there anything to read on real data (the gate, CPU)
A ridge on the same 32 bars and the same label, and the same model at depth 0, on all seven walk-forward folds of the real artifact.
If the ridge's rank IC with the held move is not above the 95 % point of 100 ridges trained on labels shuffled inside each bar, there
is nothing linear to read there; part 3 is then run once, as information, and no larger model is trained on these inputs.

## Part 3: depth on real data (GPU, after the XS1 runs)
Depth 0, 1, 2, 4 x seeds 0, 1, 2 x 7 folds, everything else equal. **The depth is chosen on VALIDATION rank IC only:** the smallest
depth whose mean over folds is within one standard error (over folds) of the best. The test result is then read for the chosen depth
alone and judged:
1. the book's mean per leg after 0.08 % a side above 0 with a day-block CI90 above 0;
2. above the ridge of part 2 on the same bars, on every seed;
3. at least 5 of 7 folds above 0.
The other depths' test numbers are printed as information.

## The lead's expectation
Part 1 passes on bed L; depth 2 is enough on bed N. Part 2: one chance in three that the ridge clears its band. Part 3: the validation
curve is flat and the rule picks 0 or 1; one chance in ten of a pass. The repair makes the model honest; it does not create a signal.

## Part 2, result (2026-12-22 19:20 UTC, commit ce523e5)
**Nothing linear to read on the deployed inputs** (23 coins, 4 h, 576 inputs): test rank IC -0.0018 over the seven folds against a 95 % point
of +0.0117 of 100 shuffled trainings. By fold: -0.000, -0.005, +0.007, -0.010, -0.029, +0.017, +0.008. Net a leg at 0.08 % a side: -14, -16,
+3, +3, -30, +10, -12 bp. As written, part 3 runs once as information and no larger model is trained on these inputs.

Positive control, added after the result: the gate on one fold with the auditor's planted signals gives an IC of +0.113 at strength 0.05
(band +0.026), +0.016 at 0.02 and +0.003 at 0.01 (bands +0.028). So one fold sees a strong signal and misses a weak one; "nothing to read" means
nothing of about that strength, not that the market holds nothing.

## Part 1, result (2026-12-22 19:43 UTC): rank correlation of the traded score with the planted signal, seeds 0 / 1
| depth | bed L (linear) | bed N (not linear) |
|---|---|---|
| 0 | 0.692 / 0.711 | 0.025 / 0.024 |
| 1 | 0.690 / 0.679 | 0.031 / 0.032 |
| 2 | 0.646 / 0.678 | 0.042 / 0.035 |
| 4 | 0.662 / 0.655 | 0.040 / 0.034 |

- **The repair works:** depth 1 on bed L is above 0.60 on both seeds (old design 0.43 and 0.46). Depth adds nothing there; 2 and 4 are a little lower.
- **Depth does not help on bed N:** no depth is above depth 0 by 0.05, so the registered statement fails. Every depth is near 0: with 100,000 rows and
  a signal worth a rank IC of 0.05, no depth finds a product of two of the 576 inputs. Whether a stronger one is found is asked on the wide panel
  (`PREREGISTERED_WIDE.md`, step 1).
