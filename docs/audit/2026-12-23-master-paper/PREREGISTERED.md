# MASTERENS on paper, day by day (2026-12-23, before any day of the book exists)

The exam ended UNDECIDED (`docs/results/masterens-exam-001.md`), and its own rule says that only a paper book on new days can settle it. Owner 2026-12-23: apply the next step.
**No money. No order is sent anywhere.**

## What runs
- The model of the exam without any change: the 2026Q2 weights of seeds 2 to 5 and the input scaling of their training days, in `lab/xs/frozen_masterens/`
  (`weights.npz` sha256 c7237a06174786c7e18d1f71156135bf50839dae0265ba329c550904e6fc24c6), with the official model code beside it. It is not retrained.
- Runner `lab/xs/xs_paper.py`, on a CPU, from Binance's public archive. Universe, features, book, 0.08 % a side and funding as in Round XS1.
- **Main book `all`:** every tradable coin, 10 % a side. The sealed coins are in it: they are spent, and a real book would hold them.
- Second book `open`: the coins that were never sealed, 10 % a side, the same as (b) of the exam. Information only.
- First day 2026-12-24. The book enters whole on that day and pays the whole entry.
- `docs/paper/masterens/positions.csv` gets each day's positions once and no recorded row is ever changed. The result is always computed from the recorded rows. The runner is
  started weekly, so positions are written up to a week after their day. The weights, the code and the rules are fixed here, so nothing can be chosen by looking.
- Funding is published once a month. Until then a day counts it as 0 and is marked as not final. Only final days are judged.

## The rules
Net in % a day of capital on the main book; days are counted from 2026-12-24.
1. **FAIL at any time:** the fall from the highest point passes 20 % (the largest of the four years was 12 %).
2. **Day 180:** FAIL if the net is below -0.05. Nothing can pass on this day.
3. **Day 365:** PASS if the net has a block CI90 above 0 and is above 0 at 0.15 % a side. FAIL if the net is at or below 0. Otherwise it goes on.
4. **Day 730:** the same rule; what has not passed by then is closed as too small to trade.

A PASS means that the owner is asked about a small real test. It does not start one. The weekly numbers are progress, not verdicts.

## How long this takes, said beforehand
One day moves the book by about 0.66 %, so the standard error of the net is 0.049 after 180 days, 0.035 after 365 and 0.024 after 730. If the edge is as large as on the
open coins (0.053), it passes by day 365 in about 45 % of cases. If it is 0.03, which I think is closer to the truth after the exam, in about 22 %, and by day 730 in about
one third. **A few months cannot settle it.** Two looks also raise the chance that a model without any edge passes from 5 to about 8 %.

## Later models
A developed model gets its own frozen folder, registration, first day and ledger beside this one, and is compared day by day with MASTER over their common days, because the
difference of two similar books is less noisy than either. Every model started here is counted when a winner is judged.

## Known answer before the first day (2026-12-23 21:09 UTC)
On November 2026, read in the exam, the runner gives the same tradable coins on every day, ranks that differ from the exam's by at most one place, and -0.28 % for book (b)
against the exam's -0.3 % (`readers/parity.py`). A second run changed no recorded row. December was downloaded; no result of it was computed.
The runner is started every Tuesday 10:17 UTC.
