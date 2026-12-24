# SHORTRISK on paper (2026-12-24, before any day of the book exists): MASTER without its most dangerous shorts

From `docs/results/whenfails-001.md`: the riskiest fifth of the shorts holds about half of the shock losses and almost none of the profit. That was seen after a registered rule
on both legs had failed, on years read many times, so only new days can test it. Owner 2026-12-24: register it as a second paper book. **No money. No order is sent anywhere.**

## What runs
- The signal is the frozen MASTER of `docs/audit/2026-12-23-master-paper/PREREGISTERED.md`, untouched. That book, its ledger and its rules do not change.
- The filter: each day, the fifth of that day's shorts (rounded up) with the highest predicted chance of an up shock is dropped (a daily move of more than 20 % over the basket inside the five-day hold)
  and the other shorts are scaled up to the leg's gross. The longs are not touched. One size, one rule; nothing is tuned later.
- The risk model: `lab/xs/frozen_shortrisk/up_shock.txt` (LightGBM, 150 trees, 13 inputs known at the decision), sha256
  2444870100c4cc1dcebba15ce7ab5b13b141908f57b3ec584bdad8dad0f8e73e. Trained once on unsealed coins, decisions up to 2026-06-23. Never retrained.
- Runner `lab/xs/xs_short.py`, ledger `docs/paper/shortrisk/`. It writes two books on the same days: `all_short` (filtered) and `all_base` (the same book unfiltered), both paying their whole
  entry on the first day, so that the comparison is fair. `open_short` and `open_base` are information. `shorts.csv` records each short, its risk and whether it was dropped.
- First day **2026-12-25**. A recorded row is never changed. Funding counts as in the first paper book; only final days are judged.

## Differences from what was read
The reading refitted the risk model every quarter; here it is frozen. Age is clipped at 200 days, because the runner loads only 210 days before the start. With that change, and still
refitted, the replay of the four years gives +0.010 for MASTER and +0.016 for OWNMSE (reading: +0.011 and +0.017), and the AUC inside the day is 0.748 (0.746).

## The rules
Main book `all`; days are counted from 2026-12-25. "Difference" is `all_short` less `all_base`, net, % a day.
1. **Does it know the danger? Day 180:** FAIL if the share of dropped shorts that met a shock is below twice the share of the kept ones. If fewer than 20 shorts have met a shock, it is read
   at day 365. In every year from 2022 on it was 3 to 4 times for MASTER.
2. **Does it pay? Day 365 and day 730:** PASS if the difference has a block CI90 above 0. FAIL if it is at or below -0.010 on day 365, or at or below 0 on day 730. Otherwise it goes on, and
   what has not passed by day 730 is closed as NOT SHOWN.
3. **At any time:** the book is closed if its fall from the highest point passes 20 %.

A PASS says that the filter helps MASTER. It does not say that the book earns: for that `all_short` must meet the rules of the first paper book with a CI95 in the place of the CI90, because
two books now run. If MASTERPAPER fails, this book is closed with it.

## How long this takes, said beforehand
The difference moves by about 0.24 % a day, so its standard error is 0.012 after 365 days and 0.009 after 730. If the true gain is 0.010, rule 2 passes on day 365 in about 20 % of cases and on day 730 in
about 31 %. **Rule 2 will most likely end as NOT SHOWN even if the filter is good.** Rule 1 is the one that can be answered within months.

## Expected by the lead
Rule 1 holds: 90 %. Rule 2 PASS: 20 %.

## Check of the runner before the first day (2026-12-24)
On 2026-11-20 .. 11-30 with `--positions-only`, so that no result of those days was computed: every short has a risk, the mean predicted risk is 0.28 for the dropped shorts and 0.07 for the kept ones, and a
second run changes no recorded row. The report ran on made-up prices only. The unfiltered book is built by the code of the first paper book (`tests/lab/test_xs_short.py`).
The runner may be started at any later time: everything it needs is frozen, so missed weeks are filled with the same positions.
