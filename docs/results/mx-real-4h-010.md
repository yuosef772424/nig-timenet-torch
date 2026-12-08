# Round 13: W2's edge does not transfer to coins it never saw; it is a property of its 23 coins

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 13" (written before any unseen-coin
prediction was made).
Status: FINAL. Run 2026-12-07 (18:35-18:56 UTC) on W2's 7 folds x 4 seeds (0 / 1 `modular-rolling-w2-001`, 2 / 3
`modular-rolling-w2b-001`); no training.

Runs:
- `readers/run_round13.sh` (`readers/unseen_coins.py`, then `seeds4.py`, `read_r6.py`, `conc_r6.py` per group).
- Output: `MyDrive/crypto/nig_timenet_runs/logs_round13/` (`unseen.log`, `seeds4_{old,new}.txt`,
  `read_r6_{old,new}.txt`, `conc_r6_{old,new}.txt`).
- Data: round 10's wide artifact (119 coins, rebuilt 2026-12-07 18:35 after runtime C's loss), each fold's own test
  timestamps. old = the 23 seen coins (23 989 rows a fold); new = 96 unseen coins (65 956-82 122 rows a fold, 65-80 of
  them trading in a fold).

## The check (a stop)
- All 28 restored fold-seed models re-predict W2's saved test tables with max |diff| 0.00e+00 on every float column.
  The models read below are W2's own.

## Pre-registered rules
avg4 pooled day P&L, mean [90 % CI], folds above 0:

| group | avg4 | folds > 0 | avg4 risk | ens4 rand | ens4 no5 |
|---|---|---|---|---|---|
| W2, round 9 (23-coin artifact) | +0.78 % [+0.004, +1.54] | 5/7 | | | |
| old (23 coins, wide build) | +0.67 % [-0.09, +1.45] | 5/7 | +0.26 | -0.46 | -0.42 |
| new (96 unseen coins) | **-2.35 % [-3.63, -1.01]** | **1/7** | -0.89 | -1.06 | -4.64 |

- **old is a usable control.** Its mean (+0.67) is inside W2's interval [+0.004, +1.54]. The wide build's cross-asset
  channels (breadth and MOM_ORTH_NATR see 119 coins) leave it about 0.1 % a day below round 9.
- **The edge does not transfer.** new fails every part of the rule: 1 / 7 folds above 0, CI below 0, below the
  top-risk placebo (-0.89) and below the random book (-1.06).
- Per the pre-registration: old holds and new fails, so **the edge is a property of the 23 coins**. The next step is
  training on the wide universe (round 10, W2w-002, queued after Y365), not more arms on the 23.
- The magnitude is inflated: new's book holds about 5 positions a timestamp (W2's 1-2), and the day P&L is the sum
  over positions. With one unit of capital a timestamp (`conc_r6` "cap1") new loses -1.3 .. -1.6 % a day on every
  seed; the sign and the order against random do not change.

## What the model learned
- **The same rule on both groups:** the margin follows the last day's relative return.
  - Its within-timestamp Spearman with ret_1d is +0.42 .. +0.57 on old and +0.45 .. +0.65 on new.
  - So the model does not read the new coins differently. It applies the 23 coins' rule "long the recent relative
    winner" to coins where that rule loses.

## Where it is right and where it fails
- new loses in folds 0-4 and 6 on every seed (folds 2 and 3: about -5 % a day summed over positions); fold 5
  (2025-06 .. 2025-12) is the only one above 0 (+1.35 %).
- The long side carries the loss: pooled long -2.15 / -3.02 % (seeds 0 / 1), short -0.00 / +0.31 %. Long share is
  0.60-1.00 (old 0.66-0.92).

## The samples it failed on
- **Filled orders.** On new, the trades whose maker order filled lose (-2.8 / -3.3 % pooled, seeds 0 / 1). The trades
  that did not fill earn (+1.8 / +1.5 %, 7 / 7 folds).
  - On old, both earn (fill +0.95 %, miss +0.67 %).
  - A long limit order fills when the price comes down to it. On the unseen coins the price then keeps falling: the
    "winner" was reversing. On the 23 it was not.
- **Coins outside the five most traded.** The five most traded new coins per fold-seed mostly earn (ZEC, AAVE, BCH,
  MKR, DASH: older, larger coins with the 23's behaviour; MASK, SFP, BNX, KAVA are the losing exceptions). Removing them makes the book worse (no5 -4.6 %). The loss is spread
  over the many smaller coins: of 65-80 coins traded per fold, only 18-32 end above 0.

## Bias
- Long bias, as on the 23 (round 11), larger on new (up to 1.00 in fold 6).
- The model's top margins on new are the smaller coins after a strong day.

## Selective use
- `conc_r6` prev+ (trades after a winning previous trade on the same coin): -0.13 .. +0.25 % a day, CI across 0. prev-:
  -2.6 .. -2.9 %. A coin-level "keep what worked" filter would remove most of the loss but not make a profit.

## Why it failed
One named cause: **the margin's rule (follow the last day's relative winner, long) is a momentum fit to 23 large
coins; on smaller coins the same move reverses, and the maker fills select exactly the reversing trades.**
- Evidence: the same ret_1d dependence on both groups; fill vs miss changes sign between them; the most traded new
  coins (large, old listings) still earn.
- This also explains round 11 (the edge sits only in the top 5 % of the margin) and round 6-9's concentration (no5 < 0):
  the edge is "momentum on the few coins where momentum holds".

## Next hypotheses
1. **W2w-002 (round 10, queued):** the same recipe trained on 119 coins. The model must then learn where the last
   day's move continues and where it reverses. If W2w holds round 6's rule on the 119 and on the 23, the edge becomes a
   rule about markets.
2. **A coin-size / liquidity input** (e.g. the coin's rolling dollar volume, rank-normalised within the timestamp), so
   the model can condition the momentum rule on it. Only after W2w: if W2w fails the same way, this is the first arm.
3. **Taker entry for the top margin, or a fill-aware label:** the miss / fill split says the maker cost assumption is
   optimistic for this book (the fills are adversely selected). Any book judged with maker fees needs this check.
