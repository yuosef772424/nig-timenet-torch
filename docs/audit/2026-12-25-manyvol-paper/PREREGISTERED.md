# `many_vol` on paper beside MASTER (written 2026-12-24, before any day of the book exists)

Round ARCH3 (`docs/results/arch3-001.md`) put `many_vol` above MASTER on days that were read many times: +0.080 against +0.053 % a day, not proven. Owner 2026-12-24: train the final version. **No money. No
order is sent anywhere.**

## What runs
- `many_vol`: seeds 20 to 23, the fold of 2026Q2 (last training day 2025-09-25, the same days and input scaling as the frozen MASTER), trained again with its weights kept, in
  `lab/arch/frozen_many_vol/weights.npz` (sha256 62a2c8b1fa1c87e01708eddf6a8665cf1cc1ef2e46c4f6fcaa07238bea4c66e6). It is not retrained.
- Runner `lab/arch/arch_paper.py`: the universe, features, book, 0.08 % a side, funding, ledger and the marking of final days of `lab/xs/xs_paper.py`; only the model differs. All tradable coins of a day are
  one cross-section, the spent sealed ones included.
- **Main book `all`**, second book `open` for information, as for MASTER. First day **2026-12-25**; it enters whole on that day and pays the whole entry.
- `docs/paper/many_vol/positions.csv` gets each day's positions once and no recorded row is ever changed.

## The rules
Days are counted from 2026-12-25; only final days are judged; net in % a day on the main book.
1. **FAIL at any time:** the fall from the highest point passes 20 % (15.7 % was the largest of the four years).
2. **Day 180:** FAIL if the net is below -0.05. Nothing can pass on this day.
3. **Day 365:** PASS if the net has a block CI90 above 0 and is above 0 at 0.15 % a side. FAIL if the net is at or below 0. Otherwise it goes on. **Day 730:** the same, then it closes.
4. **Against MASTER**, on days 365 and 730, over the days both books have: BETTER THAN MASTER if the block CI90 of the daily difference of the main books is above 0, WORSE if it is under 0, otherwise NOT
   SETTLED. This does not decide rules 1 to 3. MASTER's first day, which paid its entry, is not a common day; ours is, and that costs us about 0.05 % once.

A PASS means that the owner is asked about a small real test. Weekly numbers are progress, not verdicts. This is one of several paper books; every one is counted when a winner is judged.

## How long this takes, said beforehand
The standard error of the net is 0.050 after 180 days, 0.035 after 365 and 0.025 after 730. If the edge is 0.08 it passes by day 365 in 73 % of cases, if 0.05 in 41 %, if 0.03 in 21 %. The difference from MASTER
is harder: if all of the +0.027 is real, day 365 shows it in 21 % of cases and day 730 in 32 %.

## An accidental look at closed days, disclosed
On 2026-12-24 a smoke run of the runner, meant for June 2026, also counted 2026-07-01 to 2026-11-30, days that Rounds ARCH to ARCH3 had kept closed: with `--no-fetch` the runner ignores `--end`. One line was
printed and seen, for the open coins from 2026-06-01 to 2026-11-30 (183 days): **net -0.012 % a day, sum -2.2 %, largest fall 10.5 %.** Nothing was split, compared or read further, and the ledger of that run was deleted.
- The weights, the arm and the runner's model were fixed before it, so it chose nothing. The book starts as planned.
- It is the only number of `many_vol` on days that chose nothing, and it is not good: about half a year without profit, where the four years promised +0.080. The standard error over 183 days is 0.050, so it
  is 1.8 standard errors under that promise and does not exclude an edge of 0.05. My expectation for the paper book is lower than before it.
- Those days are no longer closed for `many_vol`. The runner now refuses any first day but its own.

## Known answer before the first day
On 2026Q2 and the open coins the runner gives the judged scores of Round ARCH3 back: no cell differs, ranks differ by at most one place, and the net of the quarter is +18.34 % in both (`readers/parity.py`).

## Read further on the owner's request (2026-12-25 00:05 UTC, before the first recorded day)
The owner asked for those days without the worst and the best 10 trades. `readers/late.py`, `late.txt`; the frozen MASTER on the same days and coins beside it. The rules above are not changed.

| net, % a day | MASTER | `many_vol` | `many_vol` less MASTER, CI95 |
|---|---|---|---|
| 2026-06 to 2026-11, the book | +0.075 | -0.012 | -0.086 [-0.207, 0.007] |
| 2026-07 to 2026-11, days no choice of ours had seen | **+0.070** | **-0.054** | **-0.124 [-0.256, -0.013]** |
| 2026-06 to 2026-11, by trade, all | +0.080 | -0.016 | |
| without the worst 10 and the best 10 trades | +0.088 | -0.008 | |
| without the worst 5 % and the best 5 % | +0.093 | -0.003 | |

- A few bad trades are not the reason: without the extremes `many_vol` earns nothing, and it wins 49.5 % of its trades against MASTER's 51.8 %.
- On the days that chose nothing MASTER is better, and the interval does not hold 0. That is evidence that the lead of Round ARCH3 came from choosing on read days.
- It is one stretch of five months. The lead's advice to the owner: do not count `many_vol` as the better model, and do not trade it.
