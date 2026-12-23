# DIR round: a direction model trained on the first-passage label (owner 2026-12-17), written before any number

Owner's idea (restated and confirmed 2026-12-17): telling the model whether the next ONE bar closes up or down is close
to random; instead walk the next 5 bars from the entry (cumulative move), ignore moves that do not pass the round-trip
cost, and let the FIRST bar that passes it name the direction (up / down). No "do not enter" option in this round
(owner: later). Code: `trainer/objectives.py` term `first_passage` (`first_passage_labels`), selection metric
`val_decision_loss`; jobs `docs/jobs/dir-{d1,dfp}-001.json` (smoke `dir-smoke-001`).

Arms (one difference: the decision head's loss), small modular model (transformer d_model 32, presets relative +
branched: the trunk learns its difficulty objective, each head its own loss), seeds 0-2 stacked, folds 0-2 (owner: 3
seeds x 3 folds first; the other folds only if DFP improves), up to 40 epochs, patience 5, best epoch by the decision
loss on VAL, artifact `/content/art1_p5` (the 4 h artifact + path labels K = 5), cost 0.0008 per side:
- `d1`: the decision trained on the one-bar outcome (payoff, bar 1) - the control the owner calls near random;
- `dfp`: the decision trained on the first-passage label (unresolved rows left out).

Read on TEST (`read_dir.py`), per fold x seed and pooled per seed; the predicted side = long if logit(long) >
logit(short):
1. Direction accuracy against the first-passage label on the resolved rows, next to always-up and always-down (the
   label's share) on the same rows.
2. The trade the label describes: enter on the predicted side, exit at the first bar whose cumulative move on that side
   passes the round trip, else at bar 5; net payoff per trade (`first_profit_payoffs`), next to always-long,
   always-short and their mean (a coin flip), on all rows.
3. Share of rows called long against the label's share up (the lean).

Accept for DFP: accuracy above the better of always-up / always-down by more than 1 point on every seed, AND mean net
payoff per trade above every trivial book on every seed, AND above d1 on at least 2 of 3 seeds. If it holds, the
remaining folds 3-6 run. A payoff below zero for every book (the likely case at 0.16 % a round trip on 4 h bars) is
reported as such: the edge, if any, is then the gap to the trivial books, not a profit.

## Amendment 1 (owner 2026-12-17, before any number): the loss grows with the bar
"The loss grows: the loss of the fifth candle is larger than the first." Third arm `dpd` (`docs/jobs/dir-dpd-001.json`):
the decision trained on `path_direction` with `allow_flat false`: a side that comes right (passes the round trip) at
bar k costs the owner's schedule w(k) = 0, 0.25, 0.5, 0.75, 0.9 for k = 1..5 and 1.0 if never; p = softmax over (long,
short). Read and judged as dfp (same rules, against d1 and the trivial books); dfp against dpd is reported, the rules
name no winner between them.

## Round 2 (written after dir-001 was read, before any round-2 number)
dir-001 failed: every arm called "long" on 91-100 % of the TEST rows in 7 of 9 fold-seeds (accuracy = the always-up
share). Named cause (`docs/results/dir-001.md`): the absolute first-passage label is mostly the MARKET's first move,
which no coin's window predicts, so the head learns the training base rate. Round 2 keeps the owner's label and
removes the market from it: `first_passage` with `relative true` (the coin's 5-bar path minus its timestamp's median
path, bar by bar), and asks whether the trunk must learn from the decision too:
- `dfpr` (`docs/jobs/dir-dfpr-001.json`): relative label, trunk isolated (as dir-001);
- `dfprj` (`docs/jobs/dir-dfprj-001.json`): dfpr + `trunk_joins [decision]`, `towers.decision.trunk_grad 1`.
Same seeds, folds and budget. Read with `read_dir.py` on the RELATIVE label (`rel_` columns): accept for an arm if its
relative accuracy beats the better of always-up / always-down by more than 1 point on every seed, its call share is
within 0.10 of the relative label's share up on every fold-seed, and its relative trade pays more than every trivial
relative book on every seed. If an arm holds, folds 3-6 run.

## Round 3: the deep side of the next bar (owner 2026-12-17, written before any number of it)
"The direction target gives the higher probability to whichever move is larger: will there be a shooting star or a
hammer." Label: up when the next bar's high goes further above the entry than its low goes below it,
log(H / entry) + log(L / entry) > 0 (`trainer/objectives.py` term `deep_side`, `data.path_labels --extremes`). This is
the "deep side" of `docs/results/deep-side-001.md`, read there only as a by-product of the high / low heads (IC +0.015,
below the last bar's own asymmetry +0.028); trained directly as a head it was never tried.
- `ds1` (`docs/jobs/dir-ds1-001.json`): absolute deep side of the next bar;
- `ds1r` (`docs/jobs/dir-ds1r-001.json`): the same minus its timestamp median (the coin against the market).
Same model, seeds, folds and budget as rounds 1-2. Read with `read_dir.py` (`deep_`, `deep_rel_` columns): accept for an
arm if its accuracy on its own label beats the better of always-up / always-down by more than 1 point on every seed
(pooled over the 3 folds), and its call share is within 0.10 of the label's share up on every fold-seed. The last bar's
own asymmetry (the deep-side-001 baseline) is the next comparison if an arm passes.

## Round 4: VOLBARRIER (written before any number of it)
dir-002: at a barrier equal to the round trip the first-passage label is "the first wiggle". Arms `dfprv1` / `dfprv2`
(`docs/jobs/dir-dfprv{1,2}-001.json`): dfpr with the barrier at 1 x / 2 x the coin's trailing 24-bar per-bar sd (at
least the round trip); rows that never pass within 5 bars are left out of the loss. Read with `read_dir.py` on the
relative label at the SAME barrier (the reader takes the barrier from the run; until it does, the cost-barrier reading
is reported and labelled as such). Accept as before: +1 point above the better base on every seed and the call share
within 0.10 of the label's.
