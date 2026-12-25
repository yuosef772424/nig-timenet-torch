# Round PROB (2026-12-25, before any number of its trainings): `many` with probabilities of a rise and a fall, and with a position bias

The owner's two requests of 2026-12-25: a version that gives the share of a rise and of a fall, as the old models did, and a version with a position bias.

## What the old records say
- **Probabilities.** The old class head was `Linear -> sigmoid` = P(up), trained with cross entropy on the window's own direction. On that absolute direction it fell back to the base rate ("always long": `docs/results/dir-001.md`), or added
  nothing between coins (`docs/results/owner-tf-battery-001.md`). Its relative version kept a weak order (AUC 0.52: `docs/results/dir-003.md`). None of those used the 158 inputs, the 700 coins and the five-day move of today.
- **Position bias.** The old TensorFlow project had it (`rel_bias` of `RelativeGQAttention`) and its review calls the code sound; no measured gain is recorded there or here. The one paired test, RELPOS
  (`docs/results/rw-001.md`), gave a rank IC of -0.0043 against its control, on 23 coins and one seed. So the bias is not proven useful by any record found; that test was small, and this one is larger.

## Arms, each `many` with one change (`lab/arch/arch_nets.py`), everything else as in Round ARCH2
| arm | change |
|---|---|
| `many_prob` | gives P(the coin's five-day move is above the day's median coin); cross entropy in place of MASTER's squared error. P(below) is one less it |
| `many_up` | gives P(the coin's five-day move is above 0), the old models' question; P(fall) is one less it |
| `many_att` | the last day also reads the eight days by attention, content only: the control of the next |
| `many_pos` | the same with a learned bias a head and distance, starting near (ALiBi's slopes) |
| `many_prob_pos` | `many_prob` and `many_pos` together |

`many` reads the last day only, so a position bias has nothing to act on there: it needs the history of `many_att`, and is judged against it.

## Stage A
Seeds 0 to 3, all 16 quarters, on the two T4 of `kaggel2`; `many` and MASTER as they were read in Round ARCH2 (one quarter of `many` is trained again first and must give the kept file back). Read once, when all 320 files are there.
1. **The bias HELPS** if `many_pos` less `many_att` is above 0 on 2022-24 and on 2024-26 and its CI95 over four years is above 0. Above 0 on both only: LIKELY. Else NO GAIN SHOWN.
2. **The probabilities are TRUE** if on both halves the Brier skill against the best constant is above 0 and the calibration error (ECE, ten bins) is at most 0.03. Beside: AUC in a day, hit rate, what happened in each bin of
   what was said.
3. **An arm goes on** if its net is above `many`'s AND above MASTER's on both halves. The finalist is the one with the highest net over four years. None: the round ends here.

Printed beside: jump part, correlation with volatility, net without the worst and the best 5 % of trades, single seeds.

## Stage B, once, for a finalist
Fresh seeds 20 to 23, 16 quarters, against MASTER, by the rules of Round ARCH2's stage B: ABOVE MASTER ON READ DAYS, LEVEL or WORSE.

## What this cannot show
All of 2022Q3 to 2026Q2 has been read many times, and 2026-07 to 2026-11 is spent and is not read here. `many_vol` won on these same four years and lost on the days after (`docs/results/arch3-001.md`). Five more arms are now chosen on
them, so even ABOVE is a candidate for new days and no proof. The sealed coins stay closed.

Time: about 45 minutes, under the hour of the futility rule, so no look is registered.

## Before the reading (2026-12-25 01:05 UTC)
All 320 files are there. The registered check asked for the kept file of `many` back; to the last digit it does not come, and cannot: the card's sums are not deterministic. The OLD code run twice differs from itself as much
as from the new code (four arms trained together, 2026Q2, seed 0: the daily rank correlation is above 0.99999 in every pair). `many` trained alone is at 0.9996, because arms in one process share the dropout draws. So the new code
trains the old arms as before.
