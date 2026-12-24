# Battery v2 for the wide daily book (2026-12-24, written before any of its numbers)

Owner task 2026-12-24: test the models, run the battery, update it to judge the best MASTER model, and draw charts. CPU, no training. Code: `lab/xs/xs_battery.py`.

Why a new one: the battery of `eval/battery.py` judges a table of single trades (mu, sigma, p_dir) and picks its best line on TEST. MASTER gives a daily order of about 197 coins and is
held as an overlapping, beta-neutral book. Its profit is a property of the book's days. The old battery is run beside it on the same scores (`lab/xs/xs_classic.py`), as information.

## Models (saved scores only, all quarters 2022Q3 .. 2026Q2)
MASTER (seeds 2-5), OURS6 (LONGTRAIN seeds 0-5), NOCOINS (seeds 2-5), OWNMSE (seeds 0-2), HALF (half of the capital in MASTER, half in OURS6; found after the fact). References: REV5, MOM30,
LOWVOL, CARRY, and 200 random signals smoothed so that their turnover is that of MASTER. The sealed coins, the days from 2026-07-01 on and CONF158 (another session's question) are not touched.

## The fifteen checks, the same for every model (net after 0.08 % a side and funding, four years unless said)
1. CI90 of the daily net (5-day blocks) above 0. 2. Net above 0 on 2022-24 and on 2024-26. 3. At least 11 of 16 quarters above 0. 4. Net at 0.15 % a side above 0.
5. Entered one day late it keeps at least half of its net. 6. Net above 0 without its 10 best days. 7. Summed profit above 0 without its 10 best coins.
8. Net above 0 inside each third of the coins by turnover. 9. Net above 99 % of the random signals. 10. What is left after a regression on the four references and the basket has a CI90 above 0.
11. Net above 0 at the neighbour settings (5 % and 20 % a side; held 3 and 10 days). 12. Every single seed above 0. 13. Deflated Sharpe ratio of at least 0.95 with 60 trials (the signals
known to have been read on these days, rounded up). 14. Largest fall at most 15 %. 15. At least 90 % of the rolling 365-day windows above 0.

Verdict: 15 of 15 SOLID; 12 to 14 PROMISING, the failed checks named; fewer WEAK. HALF has no seeds of its own: check 12 uses those of both parts.
The best model is the one with the most checks, then the higher Sharpe. "Better than" is said only if the paired daily difference has a CI95 without 0.

## What it cannot say
These days have been read many times, and several checks repeat known numbers for MASTER and OURS6 (1 to 6, 12, 14; the middle third of check 8 was +0.008 for MASTER). A full score is not evidence of profit on
new days. The exam on the sealed coins gave MASTER +0.010 [-0.017, 0.038], undecided; that stays the better estimate of doubt. Only the paper books can decide.

Expected: MASTER 14 or 15, OURS6 13 or 14, no paired difference shown.
