# Round OWNMSE (2026-12-23, before any full training): is the objective the reason our model does not pay?

Prepared by the research agent the owner asked for, from saved scores and frozen weights; checked, cut and registered by the lead. Readers: `readers/cause.py`,
`readers/frozen.py`, `readers/own_yardstick.py`. OWN = DIRECT158, E = 2022-07 .. 2024-06, J = 2024-07 .. 2026-06.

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

## Checked by the lead
- The jump part, computed again by `lab/xs/xs_jump.py`: OWN -0.013 on E, -0.061 on J, -0.037 over four years; MASTER +0.002, -0.014, -0.006. The same numbers. With MASTER in
  the place of the new arm the rule below says SUPPORTED, so the rule can be met.
- The best epoch was the first in 29 of 48 nets (19 of 24 on J), read again from the run files.
- OWN has no payoff loss: the preset `direct` switches the decision head off, so the setting `decision_loss` did nothing. The score is trained by the NIG likelihood and the
  rank IC, on a label divided by the risk the net predicts itself. Earlier notes that name a payoff loss are wrong there.
- The cause is the best supported one and not proven: no gap on E, and the 20 % clip was chosen after seeing five.

## The arm
OWN-MSE is DIRECT158 with MASTER's objective on its score and nothing else changed: the squared error against the day's z-scored raw five-day return, the outer 2.5 % of the
day dropped (`lab/direct/wide158.py --loss day_mse`, `lab/xs/xs_loss.py`), in the place of both the NIG likelihood and the rank IC. Inputs, network, batches, rate, epochs and
the epoch choice stay. Seeds 0, 1, 2, all 16 quarters, about one hour on a T4. Planted signal L: 0.432, with the old loss 0.442. It starts on gpu2 when HOLDCOIN is done there.

## The rule
Reader `lab/xs/xs_jump.py`, once, when all 48 quarters exist. Jump part: gross over the basket less the same with every daily move clipped at 20 %. Paired by day with
DIRECT158, 5-day blocks, CI95.
- **SUPPORTED:** the jump part over four years rises with its CI95 above 0, and on J it is above -0.037 (half of the way to MASTER).
- **REFUTED:** on J it stays below -0.050. Then the choice of the epoch is the next suspect (LASTEPOCH).
- **UNDECIDED:** anything else.

The nine rules of MASTERENS step 1 are read beside it (`xs_ens.py --name direct158mse --seeds 0,1,2`). They decide only whether this becomes a base to build on. Whatever the
numbers, no claim that it earns is made from these years: they have been read for more than a dozen signals. A winner goes to a paper book of its own on new days.

## Expected
The agent: supported 60 %, beats MASTER 20 %. The lead: supported 50 %, beats MASTER 10 %, because on J most nets are taken after one epoch and this arm keeps that choice.

## Not in this round
- **NOCOINS**, MASTER without attention between coins (`lab/xs/xs_dev.py nocoins`, 8 to 12 h): waits for HOLDCOIN, because it builds on MASTER.
- **VOLFREE**, no training: frozen MASTER less the daily linear part of its score in the 60-day volatility rank. +0.053 becomes +0.073, change +0.020 [-0.001, 0.042]. Found
  after the fact, so only a paper book can test it, and it needs its own registration.
- **LASTEPOCH**, DIRECT158 always trained for 8 epochs: only if this round does not support the objective.
- **SQUEEZE** on MASTER: the jumps cost it 0.006 over four years, so a guard has little to win.
