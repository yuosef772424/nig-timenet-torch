# Round NOCOINS (2026-12-23 23:27 UTC, before any training and before HOLDCOIN is read): does MASTER need to compare the coins?

Frozen MASTER loses little when its attention between coins is switched off (-0.005 a day [-0.017, 0.007], `docs/audit/2026-12-23-master-dev/PREREGISTERED.md`). A frozen test
shows what the trained net leans on, not what a retrained net would lack. If the part is not needed, the base to build on is simpler and scores each coin alone.

## Design
MASTER with the attention between the coins of a day adding zero (`lab/xs/xs_dev.py nocoins`); loss, stop rule, gate, inputs, folds, book and costs are those of Round MASTERENS.
Seeds 2, 3, 4, 5, all 16 quarters, on the owner's L4, about two hours. **It starts only if HOLDCOIN does not end as SEEN COINS PAY MORE.**

## Futility look (owner 2026-12-23), once, when seeds 2 and 3 have all 16 quarters
`xs_ens.py --seeds 2,3`. The round ends as FAIL if the mean of the two has a net at or below 0 on 2022-24 or on 2024-26, or below +0.020 over the four years. Every single seed of
MASTER earned +0.046 or more there. A good number changes nothing: seeds 4 and 5 are trained and read as registered.

## The rule, at the end
`xs_ens.py --seeds 2,3,4,5` for the nine rules of MASTERENS step 1, and `xs_jump.py` with MASTER as the parent for the paired net (5-day blocks, CI95).
- **ATTENTION IS NEEDED:** the CI95 of NOCOINS less MASTER is below 0.
- **SIMPLER BASE:** all nine rules pass and the paired net is above -0.015. Two halves of the MASTER seeds already differ by 0.016. This is a choice of convenience, not a proof.
- **UNDECIDED:** anything else; MASTER stays the base.
"Better than MASTER" is not claimed from these years, whatever the number.

## Expected
Stopped at the look 15 %, attention needed 15 %, simpler base 45 %, undecided 25 %.

## Speed change while running (2026-12-24 00:32 UTC, before anything was read)
The labels of each day are prepared once on the card and the loss is no longer waited for at every step (`lab/xs/xs_master.py`). On the L4 a step takes 17.6 ms instead of 22.5.
Weights after 48 steps are equal bit for bit, and four epochs of seed 2, 2022Q3 give the same losses and rank IC as the first run. Quarters under way were finished with the old
code. Eleven trainings run side by side, not eight. Half precision (bf16) was slower (24.0 ms) and changes the weights, so it is not used.
