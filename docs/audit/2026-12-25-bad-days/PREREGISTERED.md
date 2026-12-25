# BADDAYS: why do MASTER and MANY lose on many days in a row when one side alone is traded?

Written 2026-12-25, before any number of this round was computed. Owner's question, with screenshots of the desk's past test (all sells in
December 2026, all buys in October and November 2026: almost every day lost). The owner asked to look for the cause on the VALIDATION days, not
on those dates. This is a reading of saved scores; no arm is judged and nothing here can show that a model earns.

**Data.** 2022-07-01 .. 2026-06-08, every day scored by a fold that had not seen it, the unsealed coins of `xs_data.universe`. MASTER: the recorded
scores of seeds 2 and 3 (Drive `masterens-001`). MANY: trained again (`lab/arch` of `claude/zealous-hamilton-c9i3m3`, 24 epochs), because its scores
were not kept. Nothing from 2026-07-01 on is read.
**A trade** is the desk's: in at 04:00 UTC, out after five days or at 3 ATR, 0.16 % cost, funding. A day's result is the mean net of the trades
ENTERED on it, equal amounts, as the desk shows it. Shares 100, 20, 10 and 5 % of the coins; the riskiest fifth of the sells is dropped as in the desk.

**Questions and how each is answered**
1. MARKET OR MODEL: result of the day = result of ALL coins on that side (no model) + what the choice added. Share of the variance of the day's result, and
   of the loss on lost days, that is the first part.
2. STREAKS: runs of lost days; the worst runs of each side listed with the market's move and what the choice added. Compared with the runs of the same
   day results in random order, and of every fifth day only (trades of neighbouring days overlap by four days of five).
3. IS THE RANKING WRONG THEN: rank IC and buys less sells, on lost days against the others.
4. TRUE FAILURES: days on which the choice itself lost (buys less sells below 0). Runs, market state, and the coins.
5. KNOWN BEFORE? Fifteen or fewer conditions known at 00:00 UTC against (a) the next result of all coins, (b) buys less sells. Rank correlation by half; a condition
   counts only if both halves agree in sign and its block-bootstrap interval (10-day blocks, level 1 - 0.05 / number of conditions) excludes 0. The mean raw
   score of the day is one of them: does the model know the market's direction?

**Expected:** at 100 % the model chooses nothing, so the result is the market's; at 10 % the market is still more than half of the variance of one side.
