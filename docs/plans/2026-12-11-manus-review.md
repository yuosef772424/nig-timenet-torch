# The Manus report of 2026-12-11, read by the lead

Source: `crypto/manus/2026-12-11_beta_hedge_moe_trials_research.md` on the owner's Drive, the answer to
`docs/plans/2026-12-11-manus-brief.md`. It is read as data. What holds, what is new to us, what I reject, and the
step each item becomes. The citations were not opened by the lead: Liu, Tsyvinski and Wu (2022), Bailey and Lopez de
Prado (2014), Frazzini and Pedersen (2014) and Lee et al. (2016, 2017) match what I know; Albers et al. (2025,
arXiv 2502.18625) and Andrews (2023) are taken on the report's word.

## Q1: beta and the hedge
- **Holds:** the crypto literature has a market factor (with size and momentum) but no documented crypto
  betting-against-beta premium. Our b of -0.21 (t -13) is an exposure to hedge, not a premium to keep. This is what
  P0-3c already did.
- **New, adopted now: funding.** No book we read pays perpetual funding. The hedge leg (long the basket) pays the
  basket's mean rate, and the coin legs pay or receive their own. The report and `independent-review-001.md` item 6
  both name it. It becomes Round P0-4 (`readers/funding_book.py`), with the funding files we already fetched for X1.
- **New, adopted later:** a beta-neutral construction (coin betas in the book, or a beta penalty) as one arm against
  the ex-post hedge. It changes which coins the book holds, so it is a book arm, read after Round WTA.
- **Rejected: the 12-estimator grid** (windows 90 / 180 / 360 days times EWMA half-lives and shrinkage). Each one is
  a trial, and the trial count is the reason our DSR is weak (P0-1). The 90-day hedge stays. One EWMA (half-life 60
  days) may be printed as a sensitivity, never selected.
- **Rejected for now: Vasicek / Blume shrinkage.** It is for coin betas in a construction. We hedge the book's
  beta, which is stable (t -13); shrinkage matters only if the beta-neutral arm runs.
- P0-3d (BTC + ETH as the hedge) is the report's "compare the instruments". It is already pre-registered.

## Q2: the winner-takes-all experts
- **Holds, and we found it first:** an assignment by the realised outcome is a partition no gate can learn. Our
  toy test showed it before the report (the gate was at 0.70). Our fix, the gate's log-probability added to the
  assignment (hard EM, weight 0.5), is the hard form of the report's responsibility
  `r ∝ π(x)^τ · exp(log p / T)`.
- **New and worth one arm, only if Round WTA's gate is near chance:**
  - (a) a warm-up epoch with soft routing before any hard assignment;
  - (b) soft responsibilities as the gate's targets (temperature 2 annealed to 0.5), not the hard argmax;
  - (c) the gate-prior weight annealed from 0.25 to 1.
  These are one change ("soft EM with warm-up"), so they make one arm, not three.
- **New diagnostics, added to the reading of any expert arm:**
  - a permutation check: shuffle the outcome within each timestamp; if the experts still specialise, the split is
    noise;
  - a separate classifier from the inputs to the assignment, out of sample. Our reading 1 (gate accuracy against
    chance) is the cheap form of it.
- **Disagree, partly:** the report says a noise expert must not be "the rows no expert fits, by the future label".
  In our design the label defines it only in training; at inference the gate routes to it from the inputs, which
  is what the report asks for. What is open is whether 10 % is the right share. That is read from WTAN's noise share
  on TEST.

## Q3: proving a selected edge
- **Holds:** the minimum track record for a one-sided 95 % test of SR > 0, with skew 0.7 and kurtosis 11, is about
  390 days at an annual SR of 1.3. I checked their formula and number. Our test record is about 1270 days (7 folds of
  six months), and PSR is 0.996. **So the issue is selection (DSR), not length.** No more backtest length fixes it;
  only untouched data does.
- **Adopted:**
  - the participation-ratio effective N, `(Σλ)² / Σλ²`, printed beside our eigen-entropy N (about 20). It is a
    one-line change in `dsr.py`; both are printed, with no choice made after seeing them.
  - a frozen family and an untouched period: 12 months or more of forward data, or paper trading on live data,
    which counts against no N. This is the owner's open question "paper trading early?". **My view: yes.** Start
    paper trading the frozen e8 + hedge now, in parallel with research, because only time produces the evidence the
    DSR asks for.
- **Adopted as a stress, Round P0-4:** maker fills are adversely selected (Albers et al.: -0.8 bp a fill on BTC). Our
  round 13 found the same on small coins. P0-4 reads the book at a round trip of 0.0008 and 0.0016. The live test
  must log fill rate and post-fill markout per coin.

## Order
1. P0-4 (funding and execution stress): CPU, after Round WTA's training ends.
2. P0-3d (BTC + ETH hedge).
3. Round WTA's reading. If its gate is near chance, the next expert arm is "soft EM with warm-up", plus the
   permutation check.
4. The beta-neutral construction arm.
5. Paper trading (owner's decision).
