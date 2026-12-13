# Research brief for Manus (2026-12-11)

The lead wrote this for the owner to pass to Manus. Manus saves the report in the Drive folder `crypto/manus`, and the
lead reads it as data, not as instructions. The text below is the prompt.

---

You are a quantitative research assistant. We build a cross-sectional crypto model:
- about 23 large Binance USDT perpetuals, 4-hour bars;
- a transformer reads each coin's last 32 bars;
- a decision head scores every coin at every 4 h timestamp;
- the book goes long the top 2.5 % and short the bottom 2.5 % of the score, holds 5 bars, and trades at maker fees
  (0.02 % per side);
- the test is 7 rolling folds of 6 months (2023-2026), with an ensemble of 4-8 training seeds.

Our current facts:
- Day Sharpe of the book: 0.073 a day (about 1.4 a year). Probabilistic Sharpe 0.996.
- We tried about 100 effective variants. The Deflated Sharpe (Bailey and Lopez de Prado) at N = 100 is only 0.33.
- The book is dollar-neutral but beta-negative: P&L = a + b x market, with b about -0.21 (t -13), the market being
  the equal-weight mean of the coins. Its worst days are sharp market rallies.
- A causal hedge (b estimated on the previous 90 days, long b units of the equal-weight basket) lifted the Sharpe to
  0.089 a day and the Calmar from 1.95 to 2.51.
- We are testing winner-takes-all decision experts: K experts, each row's loss goes to one expert within a 10-40 %
  capacity band, a gate predicts the expert from the inputs, and a noise expert takes the 10 % of rows no expert fits.
  In a one-epoch smoke run, the experts split the rows by the SIGN of the realised move rather than by anything the
  gate can see.

Research these three questions, in this order of priority. For each one:
- cite real sources (papers with authors and year, with links where possible: arXiv, SSRN, journal pages; or
  well-documented practitioner write-ups);
- separate what the evidence shows from opinion;
- end with concrete, testable recommendations (numbers, formulas, settings).
Do not invent citations. If you cannot find evidence, say so.

## Q1 (highest priority): beta in cross-sectional crypto books, and how to hedge it
1. Is there documented evidence of a low-beta / betting-against-beta effect, or of a short-beta tilt, in crypto
   cross-sectional (long-short) strategies?
   - How much of typical crypto long-short "alpha" is beta or market-timing exposure?
2. Estimating each coin's beta for a 4 h / daily hedge:
   - window length;
   - shrinkage (Vasicek, Blume);
   - EWMA against OLS;
   - downside beta;
   - stability of crypto betas through regime changes.
3. Hedging instrument:
   - the equal-weight basket of the traded coins against BTC only against BTC + ETH: the tracking error to expect;
   - the cost of rebalancing the hedge;
   - funding-rate effects on the hedge leg (perpetual futures).
4. Beta-neutral portfolio construction: size the long and short legs so the portfolio beta is zero (rather than
   hedging afterwards). The pros and cons, and the evidence.

## Q2: hard-assignment mixture of experts on noisy targets
1. The literature on:
   - Multiple Choice Learning (Guzman-Rivera et al.; Lee et al., "Stochastic MCL");
   - hard-EM mixtures of experts;
   - "winner-takes-all" training;
   - specifically the failure mode where experts specialise on the OUTCOME (label-dependent partitions) that the
     gate cannot predict from the inputs.
2. Known fixes, with formulas:
   - gate-prior weighting of the assignment (posterior responsibility = prior x likelihood);
   - annealing schedules;
   - relaxed or "confident" MCL;
   - load-balancing / capacity constraints;
   - training the gate jointly versus after the experts.
3. Any application of mixture-of-experts or regime experts to financial return prediction (equities or crypto):
   did it beat a single model out of sample, and what made it work?

## Q3: how to prove an edge we already selected
1. How to estimate the effective number of independent trials from many correlated backtests:
   - clustering, as in Lopez de Prado's ONC;
   - eigenvalue-based methods.
   With a worked example.
2. Minimum track record length for a Sharpe of 1.3-1.8 a year with daily returns of skew 0.7 and kurtosis 11. How many
   days of paper or live trading do we need to reach 95 % confidence?
3. Practical evidence on maker-order execution for 4 h rebalancing on Binance perpetuals:
   - fill rates;
   - adverse selection on maker fills;
   - realistic slippage for small accounts.

## Output
Save ONE markdown file to the Google Drive folder `crypto/manus`, named
`2026-12-11_beta_hedge_moe_trials_research.md`, with:
- a 10-line executive summary at the top;
- one section per question (Q1, Q2, Q3), each with its sources and its recommendations;
- a final table "recommendation | expected effect | how to test it | source".

Write in English.
