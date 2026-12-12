# Literature scan for the E5 book (2026-12-12)

This is a summary of a Sonnet research agent's report. The agent read abstracts and search snippets only, opened no
full text, and decided nothing. The lead checked it and kept what is used below. Numbers are as the abstracts give
them; unverified items are marked.

## What the literature says, and what it means here

- **Cross-sectional crypto predictability** sits in daily-to-weekly horizons on broad universes of 1,000+ coins, and
  mostly in small, illiquid coins:
  - market, size and momentum: Liu, Tsyvinski, Wu, *Common Risk Factors in Cryptocurrency*, Journal of Finance
    2022 (NBER w25882);
  - short-term reversal and illiquidity: Günther / Fieberg / Poddig (working paper, venue unverified), and a 2024
    paper on 1,160 coins (authors not captured);
  - CTREND, a machine-learning trend factor: Fieberg, Liedtke, Poddig, Walker, Zaremba, JFQA 2025;
  - in machine-learning models, complexity adds little: Cakici, Shahzad, Będowska-Sójka, Zaremba, IRFA 2024.

  Our 23 liquid coins at 4 h sit where the premium is smallest. This fits our tiny margin IC.
- **Overfitting and selection bias:**
  - the deflated Sharpe ratio: Bailey and López de Prado, JPM 2014, SSRN 2460551;
  - the probability of backtest overfitting by CSCV: Bailey, Borwein, López de Prado and Zhu, Journal of
    Computational Finance 2017, SSRN 2326253;
  - purged and combinatorial CV: López de Prado, *Advances in Financial Machine Learning* 2018, chapter 7;
  - the t > 3 hurdle: Harvey, Liu, Zhu, RFS 2016.
- **Volatility management of momentum** improves Sharpe in equities (Barroso and Santa-Clara, JFE 2015). A
  crypto replication exists as an unverified thesis from the University of Vaasa. Round TRIO's SZR found no
  increment over E5's own size (`docs/results/trio-001.md`).
- **Funding and carry:**
  - perpetual pricing: He, Manela, Ross, von Wachter, arXiv 2212.06888;
  - the carry trade: Christin, Routledge, Soska (CMU working paper; its in-sample SR is overstated).

  There is no verified evidence that funding predicts the cross-section.
- **Meta-labelling:**
  - López de Prado, AFML chapter 3;
  - Joubert, JFDS 2022 (the DOI is flagged inactive, so verify it);
  - Meyer, Barziy, Joubert, JFDS 2023: learned sizers add little over calibrated fixed rules.
- **Deep learning:** no replicated out-of-sample result was found. The papers that hold up favour simple
  characteristics.

## Candidate ideas (registered in `docs/plans/IDEAS.md`)
1. DSR and PBO over the whole research history (DSRPBO).
2. Attribution of E5's P&L to known factors: trailing 1-6 bar returns and dollar volume (FACTATTR).
3. Meta-labelling of E5 trades. This overlaps PAYCONF and TOPCONF already in IDEAS.
4. Funding and open interest as a trade gate. This overlaps FUNDTIME.
5. CPCV path distribution: needs retraining; only if DSRPBO is ambiguous.
