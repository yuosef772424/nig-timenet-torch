# HOLDCOIN: MASTER earns as much on coins it was not trained on. The exam's weak result has another cause

Pre-registration: `docs/audit/2026-12-23-holdcoin/PREREGISTERED.md`. Full table: `docs/audit/2026-12-23-holdcoin/reading.txt`. Read once, 2026-12-23 23:57 UTC, when all 80
quarters were there.

Status: UNSEEN COINS PAY, by the registered rule.

Failure reading: not applicable (the round compares two readings of the same models; no arm was refused).

## The numbers
Net in % a day of capital, 10 % a side, 0.08 % a side and funding charged, open coins, 2022-07 .. 2026-06.

| | net | CI | Sharpe | max DD % | quarters above 0 |
|---|---|---|---|---|---|
| UNSEEN: each coin scored by the one model that never saw it | **+0.039** | 0.013, 0.067 | 1.18 | 11.0 | 13 / 16 |
| SEEN: by models that did, mean of four | +0.036 | 0.011, 0.062 | 1.15 | 12.2 | 13 / 16 |
| SEEN - UNSEEN | **-0.004** | -0.018, 0.011 | | | 8 / 16 |
| UNSEEN 2022-24 | +0.041 | 0.008, 0.074 | 1.37 | 8.5 | 7 / 8 |
| UNSEEN 2024-26 | +0.038 | -0.003, 0.079 | 1.03 | 11.0 | 6 / 8 |

Legs before cost, four years: long +0.039 unseen against +0.044 seen, short +0.030 against +0.022. Rank IC 0.057 against 0.052 to 0.058.

## What it means
- An advantage of the seen coins above +0.011 a day lies outside the interval. The sealed coins fell short of the mean random open set by about 0.027 (+0.010 against +0.037), so
  having been trained on does not explain the exam. Results on open coins need no discount for this reason.
- The long leg, which earned nothing on the sealed coins, earns on unseen open ones. So the sealed coins are another kind of coin (younger, thinner), or it was chance. This round
  cannot tell the two apart.
- It is not new evidence that MASTER earns: these four years have been read many times. The exam stays UNDECIDED and the paper book stays the judge.
- In 2024-26 the unseen long leg is thin (+0.007 before cost) and the short leg carries the book (+0.067).

## How it was run
Seed 6, five folds, on two T4 and one L4. Two sessions were lost; finished quarters had been copied and checked, and unfinished ones were trained again from the start. The first
reading used the local copy of the prices, which differs from the Colab copy in the last binary digit of the turnover of 8 coins. On the Colab copy the reading is the same, line by line.

## Next hypotheses
- NOCOINS starts, as registered: `docs/audit/2026-12-23-nocoins/PREREGISTERED.md`.
- COINKIND: on the UNSEEN scores of this round, does the long leg fade on young and thin open coins? Minutes on a CPU, no sealed data. A yes would explain the exam and give the
  paper book a reason, registered for new days only, to leave such coins out.
