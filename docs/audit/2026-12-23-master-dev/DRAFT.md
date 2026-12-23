# Round MASTER-DEV: DRAFT of 2026-12-23, NOT registered. The lead corrects it, registers it and only then starts a run

Written by the research agent after reading saved scores and frozen weights; no arm has been trained on a full span. Readers: `readers/cause.py` (saved scores),
`readers/frozen.py` (MASTER with one part changed at scoring), `readers/own_yardstick.py` (the risk DIRECT158 divides by). OWN = DIRECT158, E = 2022-07 .. 2024-06,
J = 2024-07 .. 2026-06. All of it is information, read after the fact on years that were read many times.

## What was found
1. **The gap is real on J only.** MASTER less OWN: E -0.001 [-0.035, 0.035], J +0.067 [0.021, 0.116], four years +0.033 [0.005, 0.062], two-sided p 0.05.
2. **It sits in the jumps.** With daily moves over the basket clipped at 20 %, the gross gap on J falls from +0.054 to +0.007 and over four years from +0.029 to -0.002.
   On typical moves OWN earns as much as MASTER (0.098 and 0.096), the ridge and LGB clearly less (0.059, 0.046).
   So OWN fails by the jumps, and the ridge and LGB by a weak signal: two different failures.
3. **OWN stands against the coins that jump.** Mean score rank on J of coins that jump up in the hold: OWN 0.39, MASTER 0.46; down: 0.33, 0.46. It holds inside volatility fifths.
4. **The labels point the same way.** From 2023Q3 on, in all 12 quarters, the features on which the two scores differ are those on which their labels differ on the training
   days (correlation 0.21 to 0.88 over 158 features). In the four quarters before, the correlation is negative (-0.07 to -0.58).
5. **MASTER hardly uses the other coins.** Attention is near uniform. Weights given to the wrong coins: score correlation 0.98, net -0.011 [-0.019, -0.002].
   Attention output set to zero: 0.91, net -0.005 [-0.017, 0.007], IC unchanged. Gate fixed at its mean input: 0.97, net -0.010 [-0.020, -0.000], IC +0.005.
   Most small changes cost about 0.01 with the IC intact (days 1 to 7 shuffled: +0.003), so part of the 0.053 is probably luck that any change spoils.

## Arms, each with one change
| | OWN-MSE | NOCOINS |
|---|---|---|
| what | DIRECT158 with MASTER's objective on its score: MSE on the day's z-scored raw return, outer 2.5 % dropped | MASTER with the attention between coins adding zero |
| replaces | the NIG likelihood and the rank IC on the risk-scaled label | nothing else: loss, stop rule, gate, inputs, seeds are the official ones |
| unchanged | inputs, network, batches, rate, 8 epochs, patience 3, the epoch choice | |
| code | `lab/direct/wide158.py --loss day_mse` (`lab/xs/xs_loss.py`) | `lab/xs/xs_dev.py nocoins` |
| seeds | 0, 1, 2 (those of DIRECT158) | 2, 3, 4, 5 (those of MASTERENS) |
| hypothesis | the objective is why OWN stands against jumping coins | MASTER does not need the other coins |
| cost, T4 alone | about 1 h | 8 to 12 h |

Smoke runs on gpu3, shared with another training (2022Q3 and 2024Q2, at most 3 epochs, no net read): OWN-MSE 22 s, NOCOINS 24 s an epoch, peak RAM 5.4 and 5.3 GB.
Planted signal L on 2022Q3, seed 0: 0.442 with OWN's loss, 0.432 with the MSE. **NOCOINS learns more slowly**: train loss after three epochs 1.012, plain MASTER 1.002 on the
same quarter and seed. The stop rule (train loss 0.95) will therefore train it longer; the epochs of both are printed beside the result, and the cost above is a guess.

Order: OWN-MSE first; NOCOINS does not depend on it. Both on all 16 quarters; read once, when every quarter exists, by `xs_ens.py` (`--name direct158mse --seeds 0,1,2`;
the folder `OUT/nocoins` with the default name) and by a paired reader against the parent. That paired reader is still to be written, before the first training.

## Rules
Paired by day with the parent, 5-day blocks. Two arms, so CI95 for each decision.
**OWN-MSE** asks about the cause, so its first number is the jump part: gross over the basket less the same with daily moves clipped at 20 % (OWN on J: -0.061, four years -0.037;
MASTER -0.014 and -0.006).
- Supported: the jump part over four years rises, CI95 of the paired change above 0, AND on J it is above -0.037 (half of the way to MASTER).
- Refuted: on J it stays below -0.050. Then the objective is not the cause, and the epoch choice is next (LASTEPOCH).
- Anything else: undecided. The net is printed and decides nothing about the cause.
- It becomes a candidate base only if it also passes the nine rules of MASTERENS step 1.

**NOCOINS** asks whether a simpler base is as good. Two halves of the MASTER seeds already differ by 0.016 [-0.002, 0.034], so a smaller gap says nothing.
- Attention is needed: CI95 of NOCOINS less MASTER below 0.
- Simpler base accepted for further work: all nine rules pass and the paired net (point estimate) is above -0.015. This is a choice of convenience, not a proof of equality.
- "Better than MASTER" is not claimed from these years, whatever the number.

## Multiple testing and confirmation
These four years have been read for more than a dozen signals, MASTER itself was kept because two seeds had earned on them, and the 20 % clip was picked after seeing five clips.
So a pass here selects and proves nothing. The sealed coins and the days read with them are spent and are never used for these arms.
A winner is confirmed only on days that have not happened yet: weights, scaling, universe and book frozen and committed with a date; a paper book beside frozen MASTER from the
next day; no retraining unless its schedule was written down before.

What that can show is limited. MASTER's daily net has an sd of 0.67 %, so an edge of 0.053 needs about 1000 days for 80 % power (one-sided 5 %); a gain of 0.02 over MASTER, with
the paired sd of 0.47 to 0.49, needs about ten years. So the forward book can stop a bad model and can support "above 0" after two to three years. It cannot rank two good models.
Proposed: read at 180 and 365 days; stop an arm if its paper book falls more than 25 %.

## Expected (the agent's guesses)
| | cause supported / as good as MASTER | point estimate above MASTER's mean |
|---|---|---|
| OWN-MSE | 60 % supported; net on J between 0.00 and +0.05 | 20 % |
| NOCOINS | 60 % accepted as the simpler base | 35 % |

## Not in this round
- **VOLFREE** (no training): the frozen MASTER score less its daily linear part in the 60-day volatility rank. +0.053 becomes +0.073, change +0.020 [-0.001, 0.042], better in
  12 of 16 quarters. Found after the fact among several readings, so only a paper book on new days can test it.
- **LASTEPOCH**: DIRECT158 with its own loss, always 8 epochs, no choice by validation; about 1.3 h. Only if OWN-MSE is refuted or undecided.
- **SQUEEZE** on MASTER: the jumps cost it 0.006 over four years (0.014 on J), so a guard has little left to win there.
- **nogate** is coded (`xs_dev.py nogate`) but not proposed: the frozen gate moves the score little.
