# TRENDSIDE: leaning MASTER to its longs in a rising market and to its shorts in a falling one does not raise the profit and more than doubles the drawdown

Rules: `docs/audit/2026-12-24-trendside/PREREGISTERED.md`. Table: `reading.txt` there. The owner's idea of 2026-12-24. CPU, saved scores of `masterens-001`, read once.

Status: NO, by the registered rule.

Failure reading: not applicable (a book test on saved scores, no model was trained)

## The numbers
MASTER, 5-day target, 2022-07 .. 2026-06, 0.16 % for a whole trade, funding charged. Net in % of capital a day, CI90.

| book | net | Sharpe | max DD % | 100 becomes |
|---|---|---|---|---|
| as it is | **+0.053** [0.026, 0.081] | **1.51** | 12.3 | 209 |
| LEAN, up to 75 % with the trend (judged) | +0.040 [-0.012, 0.093] | 0.55 | 26.6 | 156 |
| ONLY, one side in a full trend | +0.026 [-0.069, 0.123] | 0.20 | 50.9 | 94 |
| 75 % AGAINST the trend | +0.065 [0.010, 0.120] | 0.91 | 27.6 | 226 |

LEAN less the plain book: -0.013 a day, CI95 [-0.068, 0.044]; Sharpe -0.96 [-1.92, -0.00]. It beats 39 % of 200 copies with the trend moved in time. At fee 0: +0.060 against +0.073. Our six seeds say
the same: +0.046 against +0.051, Sharpe 0.65 against 1.51.

## Why
- **The model's profit is the gap between its longs and its shorts.** With both sides equal the market cancels out. A lean brings the market back in, and its moves are far larger than the edge.
- **The trend does not say which side pays.** Mean of a five-day trade at 0.16 %, own return:

| MASTER | longs | shorts |
|---|---|---|
| market rising | +0.11 | +0.78 |
| market falling | +0.17 | +0.37 |

  In a rising market the shorts paid more, the reverse of the idea. That is not a rule either: our six seeds have +0.41 and +0.41 there, and the book against the trend is not better with proof (+0.013
  a day [-0.045, 0.068]).
- **No single trend saves it:** by 30 days +0.063 with Sharpe 0.74, by 20 days 0.000, by 60 and 90 days +0.053 and +0.042. Every one has a drawdown of 30 to 43 %.

## Next hypotheses
- None on the lean of the legs. A timer beside the book, small and with the book untouched, is TRENDLS / TIMEPAPER (`trendls-001.md`, branch `claude/blissful-hawking-h5k0h6`), which waits for new days.
