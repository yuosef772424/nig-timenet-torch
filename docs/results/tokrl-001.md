# TOKRL: reinforcement learning (R1's GRPO and its exact control) on the DeepSeek LM leaves the ranking where the base had it and teaches the policy to stay flat: the expected reward of trading is below cost

Pre-registration: `lab/README.md`, "TOKRL" (written before the run). Status: FINAL. No candidate; GRPO = EXACT = the
base within noise (the lead's expectation).

Runs: `lab/toklm_rl.py --base panelz --mode grpo|exact` from PANEL-Z's saved weights of each fold, 400 steps of 512
contexts, KL 0.04, seed 0, folds 0-6. Logs `$D/logs_lab/tokrl_{grpo,exact}.txt`; weights and predictions
`$D/lab_runs/tokrl_panelz_{grpo,exact}_seed0/`. Two engineering faults fixed before the counted run, neither in the
numbers: the LM's logits for all 128 positions (fixed with `logits_to_keep=1`) and the Net's router hooks holding
400 steps of graphs (cleared each step); both ran the L4 out of memory at fold 2.

## Pre-registered rules
| | IC5 (folds > 0) | SR / day | folds > 0 | abstain book SR / day (folds > 0) | flat share |
|---|---|---|---|---|---|
| base (PANEL-Z as a policy: P(long) - P(short)) | +0.049 (7 / 7) | -0.019 (mean of the fold SRs) | 2 / 7 | | |
| RL-GRPO | +0.049 (7 / 7) | -0.019 | 2 / 7 | -0.084 (1 / 7) | 0.50-0.84 |
| RL-EXACT | +0.049 (7 / 7) | -0.023 | 2 / 7 | -0.077 (0 / 7) | 0.64-0.82 |
No candidate. Per fold IC5 base / GRPO / EXACT: 0 .059 / .050 / .056, 1 .037 / .037 / .038, 2 .070 / .075 / .075,
3 .048 / .044 / .049, 4 .032 / .030 / .032, 5 .050 / .059 / .050, 6 .048 / .047 / .046.

## What the model learned
- **RL moved the policy toward flat, not toward a better order.** P(flat) rose from about 0.36 to 0.45 in every fold;
  the KL to the base stayed small (GRPO 0.08-0.10, EXACT 0.015) and the ranking did not change (IC5 within +-0.01 of
  the base in every fold).
- **Why flat:** the expected reward of the policy on the training contexts sat around -2 to -6 bp a decision for
  most of training (the curves): after the 0.04 % cost a position, trading the base's view loses on average, and the
  reward-maximising answer is to trade less. RL found the honest answer of the data.
- **GRPO = EXACT.** Sampling 8 actions a context adds noise and nothing else; the exact expected reward (our main
  model's payoff loss) reaches the same place with a fifth of the KL.
- **A by-product worth keeping:** the base scored as P(top third) - P(bottom third) ranks better (IC5 +0.049, 7 / 7)
  than the same model scored by its expected z (+0.039, tokdepth-panel-001): the tail bins' centres add noise.

## Where it is right and where it fails
Right in fold 2 (IC5 +0.075, book +0.198 / +0.207) and fold 4 (+0.089 / +0.068); wrong in folds 1 and 5 for GRPO's
book and 0, 1, 5 for EXACT's. The abstain book (only the coins whose most likely action is long or short) loses in 6
of 7 folds in both arms: the coins the policy still wants to trade are the ones its base view is most extreme on.

## The samples it failed on
The short leg again (GRPO shorts -0.057 % a trade, EXACT -0.083 %; longs -0.004 / +0.007 %). The longs are almost
never in the top momentum decile (1-3 %): a reversal policy whose short side is hit by the bottom tail's rebound.

## Bias
Toward flat (by design of the reward with cost) and toward reversal; no market bet (the book is centred).

## Selective use
The policy's own abstention is the selection rule here, and it does not help (abstain book negative 6-7 / 7).

## Why it failed
One named cause: **RL elicits what the base model knows; the base's 5-bar relative view is worth less than the cost
of acting on it, so the reward teaches abstention, not skill.** R1's RL worked on a base that already held the
answers; ours holds an IC of about 0.05.

## Next hypotheses
1. **TOKMARGIN:** score every TOKLM / TOKPANEL arm by P(top third) - P(bottom third) instead of the expected token
   value (the base's +0.049 against +0.039): a scoring change, read on the saved predictions of folds 0-6 is not
   enough (already seen); judge on the sealed period after LABREFRESH.
2. RL is not the lever while the base's edge per trade is below cost; it returns to the list only with a base whose
   gross edge clears the cost (FOREST_MAP section 2: a longer horizon or a lower-cost venue).
