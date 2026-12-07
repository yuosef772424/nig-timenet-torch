# Round 15b: split needs no market hedge, but it does not survive taker cost and is still concentrated

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round 15b" (written before it ran). Owner
question 2026-12-07: why was the battery not used?
Status: FINAL. Run 2026-12-07 19:39-19:41 UTC on W2's four seeds; no training.

Runs:
- `readers/books_side.py OUT_A OUT_B {rel,abs} {0.0004,0.0016}`, output
  `MyDrive/crypto/nig_timenet_runs/logs_round15/stress_*.txt`.
- The rel 0.0004 run reproduces round 15 exactly (split +0.948 %).

## The battery
- The battery ran on W2's four seeds (`battery_report.txt` / `battery_profit.json` in every fold folder of
  `modular-rolling-w2-001` and `-w2b-001`). Its verdict is "not tradable" on 25 of 28 fold-seeds and "marginal, needs
  verification" on fold 1 (seeds 0, 1, 2). The pre-registration said 27 of 28; 25 is the count.
- That verdict was not reported in rounds 6-15. It should have been: it is the project's own trust check.
- It reads another strategy than our book:
  - its signal is `mu` (the mean head), ranked over the whole fold (round 11: mu books lose);
  - it uses the coin's own move, at 0.16 % a round trip (taker).
- Our book reads the decision margin within a timestamp, relative to the market, at 0.04 % (maker).
- So its verdict does not judge split. But two of its conditions are risks for split, and they are read here.
- Y365 and W2w-002 run without the battery (the fast path, `battery: false`). Their split book is read under the same
  two conditions instead (`/content/chain4.sh`).

## Pre-registered rules
split, avg4 pooled day P&L, mean [90 % CI], folds above 0, seed sd; no5 = without the fold's 5 most traded coins:

| return | cost | split | folds > 0 | sd | split no5 | base |
|---|---|---|---|---|---|---|
| rel (judged) | 0.0004 | +0.95 % [+0.26, +1.67] | 6/7 | 0.09 | +0.08 % [-0.31, +0.49] | +0.78 % |
| abs (no hedge) | 0.0004 | **+0.85 % [+0.20, +1.51]** | 6/7 | 0.19 | +0.23 % [-0.30, +0.76] | +1.57 % |
| abs | 0.0016 (taker) | **-0.57 % [-1.21, +0.10]** | 3/7 | 0.18 | -0.53 % | -0.01 % |
| rel | 0.0016 | -0.46 % [-1.15, +0.27] | 2/7 | 0.12 | -0.67 % | -0.80 % |

- **No hedge needed:** split holds round 6's rule on the coin's own move (+0.85 %, 6 / 7, CI > 0). Its two sides hedge
  the market by construction. base looks larger on abs (+1.57 %), but its seed spread is 0.61 and it is long-biased:
  it is partly the market's rise.
- **The edge does not survive taker cost:** at 0.16 % a round trip, split falls to -0.57 % (3 / 7 folds).
  - The gross edge is about 0.11 % a trade: raising the cost by 0.12 % moves the day by -1.42 % (about 12 sized
    trades a day), so +0.85 % a day at 0.04 % is about 0.07 % net, 0.11 % gross a trade. Maker fills are a
    condition of the book, not a detail.
- **Still concentrated:** split no5 is about 0 (+0.08 % rel, +0.23 % abs, 4 / 7 folds). Round 10's concentration
  test is not passed by W2's split. That is W2w-002's question.

## What the model learned
- The decision margin's extreme tails earn about 0.11 % a trade on the 5-bar move, before cost. That is a real but
  thin edge: maker cost (0.04 %) keeps most of it, taker cost (0.16 %) takes all of it.

## Where it is right and where it fails
- abs 0.0004: split loses only fold 4 (-2.65 %, deeper than on rel). Without a hedge, the period where every book
  lost is worse.

## The samples it failed on
- Every fill at taker cost; the trades outside the five most traded coins of each fold.

## Bias
- split is balanced (half long, half short), so its abs and rel results are close. base is long-biased, so abs flatters
  it.

## Selective use
- Not read here.

## Why it failed
One named cause: **a gross edge of about 0.11 % a trade, smaller than a taker round trip.** Its tradability depends on
maker fills. Round 13 showed that maker fills are adversely selected on small coins. On the 23 coins round 13's base
book had fill +0.95 % and miss +0.67 %, so there the fills were not adverse; this is not yet read for split.

## Next hypotheses
1. **Fill / miss for split on the 23** (free reading). If its fills are adversely selected, the maker assumption fails
   and the book is not tradable.
2. **W2w-002** answers the concentration (no5).
3. **The battery should read the judged book:** add the decision margin (split) as a battery signal, so its verdict
   applies to what is judged (code change, rule B7 card).
4. **A longer hold** (10 or 20 bars) to raise the gross edge per trade above the cost: free to read on the existing
   tables (`fwd(j, k)`), and one config change for training.
