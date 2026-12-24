# Round WHENFAILS (2026-12-24, written before any number is read): when do the trained models fail, and could it be known?

Owner, 2026-12-24: one number is not a fair judge of a model on a market this hard to predict. One loss on a short can erase fifty wins; that is real money, but in a test
it blames the model for what nobody could know. So: read WHEN the trained models win and lose.

**Status of the evidence:** exploratory. The four years 2022-07 .. 2026-06 have been read for more than a dozen signals. Nothing here can show that a model earns; a finding
is a hypothesis for the paper book. No sealed coin and no day from 2026-07-01 on is loaded. No training of a network; saved scores only. NOCOINS (running elsewhere) is not read.

## Models
MASTER (seeds 2-5), OWNMSE (0-2), DIRECT158 (0-2), DIRECTW depth 2 (0-2, 2024-26 only), as the mean of the seeds' daily ranks; MOM30 and LOWVOL; and 20 RANDOM signals, the
trivial baseline of every measure (rule C1). Book, costs and universe: `lab/xs/xs_book.py`, unchanged. Before reading, the nets of `ownmse-001` must come back (+0.053, +0.031, +0.020).

## Unit
A trade: decision day, coin, side, held 5 days. The book is the mean of five overlapping days of decisions, so its gross is exactly the sum of its trades. Returns are over the
basket. A trade's cost is a full round trip, 0.16 %, plus funding (the book pays a little less, because days overlap).

## Part 1. Is the money number unfair?
- How many median wins the worst 1 % of trades erase, and the share of all profit that comes from the best 1 %.
- Three yardsticks: money; FAIR, every daily move over the basket clipped at 20 % **on both sides**; ONE-SIDED, only the losses clipped (what "do not count the shock" means
  if it is taken literally). Prediction: ONE-SIDED makes the RANDOM signals profitable, so it cannot be used.

## Part 2. Could the shocks be known?
A shock is a daily move of more than 20 % over the basket, against the position, inside the hold. A small LightGBM predicts an up shock and a down shock for every coin and day
from what is known at the decision (the variables of part 3), refitted every quarter on earlier days only. Read: AUC inside the day against volatility alone; the share of shock
losses that falls in the riskiest fifth of each leg.

**Rule SQUEEZE (the open idea, both legs):** every day drop the fifth of each leg with the highest predicted risk of a shock against it, and scale the rest of the leg back to
the same gross. WORKS if net less the mean of 20 random drops of the same size has its CI95 above 0 over four years, and is above 0 on 2022-24 and on 2024-26, for MASTER and for OWNMSE.
FAILS if it is at or below 0 over four years for either. Otherwise UNDECIDED. One rule, one size, no search.

## Part 3. When?
25 readings: nine coin variables on each leg (age, turnover, 60-day volatility, 5-day return, 30-day return, funding, volume spike, largest daily move of 30 days, disagreement
of the seeds) and seven market variables on the book (30-day basket return, 20-day basket volatility, dispersion, share of coins with a shock in the last week, mean funding, mean
disagreement, the book's own last 20 days). All known at the decision. Coin variables: top less bottom third of the leg that day. Market variables: top less bottom third of the
trailing 365 days. Net a trade in bp; standard error from blocks of 10 days.
- **REAL:** |z| above 3.1 for MASTER over four years (25 readings), the same sign on both halves, and in OWNMSE the same sign with |z| above 1.65.
- **HINT:** |z| above 2 for MASTER, the same sign on both halves and in OWNMSE.
- Expected by chance alone: 0.05 REAL, about 0.3 HINT.
Also printed, and not usable by a rule because it is known only afterwards: the result by what the basket did during the hold.

## Expected by the lead
Part 1: ONE-SIDED fails as predicted (95 %). Part 2: shocks are partly foreseeable, AUC 0.70 to 0.80, mostly through volatility; SQUEEZE works 20 %. Part 3: 0 to 2 REAL.

## Amendment 1 (2026-12-24, after `reading.txt`, before the numbers below exist): a yardstick that is fair, and three checks
**Why.** FAIR is not fair. It turns LOWVOL from -0.094 into +0.012 on 2024-26, though LOWVOL knows nothing: clipping forgives whoever shorts dangerous coins the price of the
danger. And the last table of `reading.txt` (by the basket's move) counts returns over the basket, while the book is neutral in beta and not in dollars, so it is misleading.

**EXPECTED** charges a trade for the danger it chose and not for the draw. The part of a daily move beyond 20 % over the basket is taken out of the trade and replaced by the mean
of the same part over the other coins of its risk class: the same day, the same tenth of the predicted risk (part 2, up and down apart). RISK-BLIND luck is money less EXPECTED.
- **Valid** if the RANDOM mean and LOWVOL each stay within 0.010 % a day of their money number over four years. If not, no model is read with it.
- A model whose money less EXPECTED has its CI95 below 0 **picks the wrong coins inside the risk class: a fault, not luck.** If the CI95 holds 0, the difference is called luck.
- Skill: EXPECTED less the mean of the 20 RANDOM signals, CI95 above 0.

**Checks.** (a) The REAL finding, longs in coins with a large move in the last 30 days: the same contrast for the RANDOM longs. If they show it too, it is a fact of the market and
not a skill. (b) The book's real net by the basket's move, and the seven market variables on that net. (c) SHORT-ONLY SQUEEZE: the rule of part 2 on the short leg alone.
It was chosen after seeing that the riskiest fifth of the longs earns half of the long leg, so its number is a hypothesis for a paper book and gets no verdict.
