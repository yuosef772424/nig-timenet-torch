# Blind audit of the trainer and of `lab/hf` (2026-12-22)

Owner task: an audit that is not biased by the project's context. The auditor was a subagent that got the source without comments and
docstrings, the config of the deployed Y365 job, candles to 2026-06 and no project documents. Its report follows unchanged below.

## The lead's check of it
| finding | checked how | result |
|---|---|---|
| 1 traded head paid on the raw move | the job config: `payoff.relative: false` | confirmed; its P&L numbers not repeated |
| 2 "relative" label holds the market | `trainer/objectives.py::_label` demeans, then scales; `label_check.py` on other candles | confirmed: low volatility has IC +0.33 when the market falls and -0.25 when it rises; +0.00 and +0.06 after swapping the order |
| 3 epoch chosen on heads that are not traded | `selection_metric: val_rank_ic_min_reg` | confirmed in config; the correlations not repeated (idea SELMET was open already) |
| 6 trunk gets no direction gradient | preset `branched`: `trunk_grad` 0.0 for every tower and the decision head | confirmed; it was a choice of the project, its cost is the auditor's measurement |
| 4, 5 HF book one-sided, no edge at 4 h | agrees with `docs/results/hf1-001.md` | consistent |
| 7 to 10 | not repeated | the auditor's word |

The auditor did not have the real feature list, so its real-data numbers for the trainer are indicative. It shows design faults, not
that repairing them makes money: its own tries of the obvious repairs mostly did not help. XS1 does not share faults 1 to 3: its label is
cross-sectional, its book is beta-neutral, and the score that is trained is the score that is traded.

---

# Independent audit: pipelines A and B

## 1. Verdict
I found no bug that invalidates results: labels, causality, split and simulator arithmetic passed. The design does not match the goal: both pipelines carry market direction, and A picks its epoch on a head it does not trade. Neither showed a reliable out-of-sample profit in my runs, and I have not shown that any fix below creates one.

Test bed for A: supplied candles, one fold (test 2025-10 to 2026-04). Real data: 3 seeds. Planted signals of known strength: one seed per arm, mostly with a 1-layer trunk ("L1"); the full config scored about the same (recovery 0.445 vs 0.43). "Recovery" is the correlation with the planted signal.

## 2. Findings, most important first

**1. A: the traded head is paid for market direction. DESIGN, VERIFIED.** `trainer/objectives.py::_payoff_move`, `relative: false`.
- 59% of 5-bar return variance is the common market move, but the rule trades coin differences.
- With labels shuffled between coins inside each bar, training payoff still reached 0.0015 (real: 0.0015 to 0.0016). So the training gain is market timing or memorising. Validation payoff was negative at the last epoch in all 3 seeds.
- `trade/book.py::split_sides` needs margin > 0 for a long and < 0 for a short: 22 to 48% of test bars would have one leg only.
- Against the obvious fix: `relative: true` cut same-sign bars from 13% to 1%, but planted recovery did not move (0.43) and planted P&L fell from 48 to 41 bp.
- Fix: beta-neutral payoff, and one rule in test and bot. This buys neutrality, not proven edge.

**2. A: the "relative" label is not market-neutral. DESIGN, VERIFIED on labels, no retraining.** `objectives.py::_label`.
- It demeans, then divides by risk, so (beta - 1) x market remains: 19% of 5-bar label variance.
- A pure low-volatility score has IC +0.32 when the market falls and -0.26 when it rises.
- Fix: scale, then demean (market share 2%; ICs -0.02 / +0.06), or use a trailing-beta residual (0.3%).

**3. A: epoch selection ignores the traded head. DESIGN, VERIFIED.** `trainer/selection_metric.py`, `val_rank_ic_min_reg`.
- It scores 1-bar mean heads. The trade uses the 5-bar decision head, which shares no direction-trained parameters with them.
- Correlation over 8 epochs with the decision head's validation IC: -0.84, -0.12, -0.73.
- Against the obvious fix: decision validation IC peaked at epoch 8 in all seeds, but at about zero (+0.002, -0.004, -0.011), and test P&L was lower there than at the chosen epoch. That head has no measurable signal, so a better metric alone will not help.
- The metric partly rewards a volatility sort: -volatility alone has test IC 0.103 at 5 bars; the mean head got 0.063 to 0.085, and trading it lost 4 to 17 bp a leg.
- Fix: after 1 and 2, select on beta-neutral 5-bar IC or P&L of the traded score.

**4. B: the book is unhedged, and the second model makes it more one-sided. DESIGN, VERIFIED.** `hf_run.py::judge`, `book`.
- The first label is cross-sectional, but trades are single legs with no balancing. The market part has 1.48x the variance of total daily P&L for the first model alone, 0.96x with the judge.
- Daily |net side|/trades rises from 0.29 to 0.61 with the judge, whose score varies 0.150 between sides by hour and 0.035 between coins. With it, 99% of hours with 2+ trades are one-sided.
- Average P&L is not a market bet (daily correlation about 0.1); the market is unpaid risk.
- Against the obvious fix: training the judge on market-relative P&L made it worse (-11.1 bp a trade vs -5.6).
- Cheapest test: matched long/short pairs, labelled on pair P&L. Not run.

**5. B: no edge at 4 h, even before fees. VERIFIED, one seed.**
- First-model IC 0.0139; a one-line reversal rule gets 0.0142.
- Limit-order gross a trade: -3.5 bp (first model), -1.1 (with judge). Net: -8.0 and -5.6. Both daily confidence intervals are below zero.
- Daily P&L: first model -0.108%, random book -0.071%, with judge -0.045%.
- B's own audit fails 4 of 6 checks (FILL, COST, TAIL, CROWD).
- Approximate break-even IC: 0.018 at 4 h, 0.008 at 20 h (maker); 0.064 and 0.028 (14 bp taker). Test longer holds before adding models.

**6. A: the transformer gets no direction gradient. DESIGN, VERIFIED.** Preset `branched`, `towers.py`.
- Stem and trunk (71% of parameters) get exactly zero gradient from every direction loss. Only the "difficulty" (volatility) loss trains them. Direction towers see that code plus the last 4 bars.
- Planted signal 12 bars back: recovery 0.05, against 0.41 for a ridge on 32 bars.
- Planted drift captured: full model 50% of oracle, ridge on 32 bars 78%, ridge on 4 bars 72%. So most of the gap is not missing history; the network also uses its 4 bars worse than a ridge.
- `tail_bars: 32` (with a 5-bar mean label) raised the old signal to 0.35 (decision) and 0.43 (mean). Opening the trunk did not: 0.055 and 0.115, although I confirmed gradient reached it.
- A real-data ridge had IC of about zero or below on 4 and 32 bars, so longer history is not shown to pay.
- Fix: keep a ridge as the benchmark; give towers the full window if it beats 4 bars on real data.

**7. A: the assumed fill is optimistic. DESIGN, VERIFIED.** Fill at signal close, 0.02% a side.
- Limit orders simulated on 5 m candles: 6 to 8% of legs never fill, and those did better (+27 to +38 bp gross vs +9 to +22).
- Net a leg by seed: 11.9 / 0.7 / 4.2 bp becomes 6.6 / -5.7 / -1.7; at 14 bp taker cost, 1.7 / -11.2 / -7.4. The live taker fallback would fall somewhere between and was not simulated.
- Fix: score A with B's simulator.

**8. A: one fold cannot decide anything. VERIFIED.**
- Standard error is about 12 bp a leg; my seeds had t = 0.98, 0.06, 0.36.
- 5-bar labels overlap (lag-1 autocorrelation 0.80): 4,352 training bars are about 1,100 independent periods.
- Fix: 4 to 6 coins a side, pooled folds, day-block intervals.

**9. A: horizon and learning rate. Planted data only, one seed.**
- 5-bar label for the mean head: recovery 0.46 to 0.57.
- Learning rate 1e-3: decision recovery 0.43 to 0.55, but planted P&L 41 to 37 bp and mean head 0.46 to 0.35. Unsettled.

**10. Smaller points, READ.**
- No funding in either P&L; about half of B's trades cross a funding stamp.
- The 23 coins look chosen with hindsight.
- The last 15% of each training span only picks an epoch, so the traded model is 5 to 11 months stale.
- MINOR: `summary` charges 16 bp taker cost, the simulator 14.

## 3. Checked and correct
- A labels: 4,600 random rows recomputed from 5 m candles match for all path bars. The low label differs on 9 rows, all 2025-10-10, where it hits its +100% clip.
- A inputs: changing all later candles moved none of 80,132 earlier rows. Live build equals training build. Price/volume scaling uses earlier days only.
- Purge and embargo match the 5-bar path. EMA, clipping and whole-timestamp batches are fine.
- Shuffled labels: test IC 0.006 (A), 0.00006 (B). No sign of a leak.
- B simulator: an independent version agrees on 4,000 trades; slightly pessimistic on a driftless path. Features and label are causal, folds walk-forward.

## 4. Not checked
- A's real feature list: it is in a `meta.pkl` I do not have. I used the package's 18 defaults, so A's real-data numbers are indicative; the structural points come from config and code.
- Other folds, the GPU path, funding, delisted coins, B at 12 h, `hf2`, `hf3`.
- Whether the fixes together make money.

One arm (`L1_mu5_join`) was misconfigured; I stopped it and replaced it with `L1_mu5_joinclose`.
Scripts and logs: /tmp/claude-0/s/626510371215/scratchpad/blind/work/ (`harness.py`, `plant.py`, `e_*.py`, `b_*.py`, `logs/`).
