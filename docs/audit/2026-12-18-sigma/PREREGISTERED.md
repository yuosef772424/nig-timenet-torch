# SIGMACHECK pre-registration (written before any number; owner 2026-12-18)

Owner: test turning sigma (the NIG predictive sd) into profit, and check whether sigma can be produced by traditional
methods, i.e. whether the model found a loophole ("a big recent move gives a high output") or a real feature.

Data: this project's relative model, `flipdecomp-001` P (plain) and C (XSCENTER), folds 0-2, seeds 0-4 averaged per
row (the seed mean), TEST rows; `/content/art1` (4 h bars). Traditional, PAST-ONLY predictors per row, from each
coin's own bar series: last bar abs return, last bar range (high - low) / close, mean abs return of the last 6 and
24 bars, sd of the last 24 one-bar returns, NATR_14 at the last bar, and HAR = the mean of the ranks of the 1-, 6- and
24-bar ones (no fitting). Script `sigma_check.py`.

H1 (traditional): sigma's within-time rank IC with the next abs return and range is matched by the best traditional
predictor (within 0.02), and its partial IC beyond them (rank OLS within time) is < 0.02 -> sigma is a known
volatility forecast (volatility clustering), learned well. If the partial IC >= 0.02 on every fold, sigma adds skill.
H2 (loophole): a leak would show as sigma ranking the NEXT bar's move better than any past-only predictor can AND
better than it ranks the move it could see (the last bar). Read: IC(sigma, next abs move) vs IC(sigma, last abs
move) vs the traditional ICs. A sigma that tracks the past more than the future is clustering, not a leak.
H3 (profit), books per time, holding h = 1, 6, 24 bars (non-overlapping rebalances), 0.08 % a side:
- the mu quintile long-short (C's mu) with equal weights vs 1/sigma weights vs 1/NATR weights (each leg scaled to the
  same gross): 1/sigma sizing is useful if it raises the book's Sharpe on every fold AND beats 1/NATR sizing;
- the low-volatility book (long the calmest sigma quintile, short the wildest; and the same by NATR): pays if the net
  mean is > 0 on every fold at some h fixed in advance as h = 24 (one 4-day hold), the others reported.
Expected by the lead: H1 holds (sigma ~ HAR / NATR; the uncertainty head mostly re-learns volatility clustering), no
leak (the art1 labels are future-only by construction, rule label_time), sizing helps the Sharpe a little, the
low-vol book does not pay after cost at h = 1 and is the only candidate at h = 24.
