# Round H8TRAIN (2026-12-24 12:23 UTC, before any training): the 8 h target, trained after all

The gate of Round H8 was closed: on a guess of the net's advantage (1.82 times the ridge) the cost eats the profit (`docs/results/h8-gate-001.md`). The owner orders the training on
2026-12-24, on a Colab T4. It is worth one thing the gate cannot give: the real advantage of a net at 8 hours in the place of a guess carried over from daily data.

## The model
MASTER without attention between coins (`docs/results/nocoins-001.md`, as good as MASTER and lighter): `lab/xs/xs_dev.py nocoins ROOT OUT --h8 --group 3`. Data, target and universe of
Round H8 (`lab/xs/xs_h8.py`): the 158 features on 4 h candles, eight steps of 8 h, the return of the next 8 h. Loss, learning rate and stop rule (training loss 0.95) unchanged. One
change for speed: a step holds the three moments of one day, so an epoch has as many steps as in daily MASTER. 16 quarters, seeds 2, 3 and 4.

## The book: five ways of holding, chosen on 2022-24, judged on 2024-26
10 % a side, beta-neutral, 0.08 % a side, funding. New positions every 8 h held 8, 24, 48 or 120 hours, or **band**: a held coin leaves only when it falls out of the best (worst) 30 % of the
coins. Band is new and is there to save cost; it was not run on any forecast before this text. Reader: `lab/xs/xs_h8_read.py`.

## Futility look, once, when seed 2 has all 16 quarters
STOP if no way of holding has a net above 0 on 2022-24 and on 2024-26 both. A good number changes nothing.

## The rule, once, on the mean of seeds 2, 3 and 4
The way with the highest net on 2022-24 is taken.
- **PAYS:** its net is above 0 on 2022-24, its CI90 on 2024-26 is above 0, and the same positions traded four hours later still have a net above 0 on 2024-26.
- **DOES NOT PAY:** its net is at or below 0 on 2022-24 or on 2024-26.
- **UNDECIDED:** anything else.
Information only: the cost a side at which the net is 0, the net at 0.02 % a side (orders that wait in the book, as if all were filled at the same price, which is too kind), single seeds.
PAYS would lead to a paper book and to nothing else: these years were read many times.

## Expected
Stopped at the look 65 %, does not pay 20 %, undecided 8 %, pays 7 %.

## Change before any quarter was finished (12:31 UTC): at most 24 epochs
The stop rule (training loss 0.95) was made for the 5-day target. Here the loss falls much more slowly (0.983 after 16 epochs of 2022Q3), so every quarter would run to the cap of 60 epochs.
The cap is now 24, the length at which our own model did best (`docs/results/longtrain-001.md`); the loss rule stays. Seen until now: the training loss and the validation rank IC of the
first epochs of two quarters, no test day. Both quarters start again. Adam runs in its fused form and the validation rank IC, which chooses nothing, is printed every sixth epoch.
