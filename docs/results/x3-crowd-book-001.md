# X3: a model-free crowding book passes at its threshold; the 50 / 50 mix with E5 cuts the drawdown by a third

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round X3" (written before it ran), and its
amendment (after it ran: information only).
Status: FINAL.
Failure reading: not applicable (the arm passed its rule)

Owner, 2026-12-08: "crowding can be a book of its own".

Runs on Colab at low priority beside R1's training:
- `readers/x3_crowd_book.py` → `logs_roundr1/x3.txt`;
- `readers/x3_check.py` → `logs_roundr1/x3_check.txt`.

The data:
- 23 coins;
- Binance vision 5-minute metrics, with the price = open-interest value / open interest;
- the fold test windows of screen_x1.

The book, per 4 h bar:
- long the 3 coins with the lowest top-trader long / short ratio and short the 3 with the highest, 1 / 6 of capital
  each;
- a held coin stays while it ranks within 6 of its end;
- the signal is read one bar earlier;
- maker 0.0002 per side.

## Results (per capital)
| line | %/day [block 90 %] | folds > 0 | year | maxDD | Calmar | turnover / day |
|---|---|---|---|---|---|---|
| **X3** | +0.082 [+0.022, +0.138] | 6/7 | +30 % | 29.7 % | 1.0013 | 0.09 |
| X3 taker | +0.076 [+0.017, +0.133] | 6/7 | +28 % | 30.2 % | 0.92 | 0.09 |
| long leg (buy the least crowded) | +0.086 [+0.024, +0.153] | 7/7 | +31 % | 23.9 % | 1.31 | |
| short leg (sell the most crowded) | -0.006 [-0.097, +0.073] | 2/7 | -2 % | 63.5 % | -0.04 | |
| X3 in 2022 (not screened) | +0.039 [+0.002, +0.090] | | | | 2.31 | |

Variants, printed and counted for nothing:

| variant | %/day | folds > 0 | Calmar | turnover / day |
|---|---|---|---|---|
| no buffer | +0.074 | 6/7 | 1.11 | 0.69 |
| K 1, buffer 2 | +0.091 | 4/7 | 0.49 | |
| K 5, buffer 10 | +0.065 | 6/7 | 0.88 | |
| lag 0 | +0.082 | | 0.99 | |
| lag 6 (one day) | +0.094 | 7/7 | 1.21 | |
| FUND | +0.024 | 4/7 | 0.25 | 1.73 |
| TOP_LS + FUND | +0.047 | 6/7 | 0.46 | |

Beside E5 (Y365 four seeds, maker, netted and marked, per capital), on the same days:

| line | %/day [block 90 %] | folds > 0 | maxDD | Calmar | worst month |
|---|---|---|---|---|---|
| E5 | +0.146 [+0.068, +0.240] | 7/7 | 27.8 % | 1.92 | -19.0 % |
| X3 | +0.082 [+0.022, +0.138] | 6/7 | 29.7 % | 1.00 | -17.5 % |
| **50 / 50** | +0.114 [+0.061, +0.173] | 7/7 | **17.9 %** | **2.32** | -13.3 % |

The day correlation of E5 and X3 is +0.368.

## Placebos
- Pre-registered (TOP_LS shuffled across coins within each bar): X3 is above 100 % of 50 draws (median -0.28, p90
  -0.27).
  - This test is weak. A signal reshuffled every bar trades every bar, so fees alone sink every draw.
- Amendment (coin names permuted once per draw, keeping persistence and turnover): X3 (1.001) is above 94 % of 50 draws.
  - The median draw is -0.06, the p90 0.30 and the maximum 1.24.
  - The book's form (slow, long the uncrowded) earns nothing on a random coin labelling; the signal does.

## Verdict
**X3 passes, at the threshold.**
- Every pre-registered rule holds:
  - a block CI > 0 and 6/7 folds;
  - Calmar 1.0013 >= 1.0;
  - above 100 % of the pre-registered placebos.
- **It joins E5 as a second book:** the 50 / 50 mix's Calmar is 2.32 against E5's 1.92 on the same days.
- The amendment's fairer placebo (94 %) agrees.
- The margin over the Calmar threshold is 0.001. This is a pass by the rule, not a strong book on its own. Its
  value is as a diversifier: the mix gives up 22 % of E5's mean (+0.114 against +0.146 % a day) and cuts the
  drawdown by a third (17.9 % against 27.8 %).
- Before money, it is paper-traded with E5 on live data at maker fills, as judged (lag 1 bar).
  - The one-day-lag variant (Calmar 1.21) is tracked beside it, not adopted: it was not judged.

## Reading
- **The contrarian edge is in buying, as in E5.**
  - Buying the coins top traders are least long on earns on its own: 7/7 folds, Calmar 1.31.
  - Selling the most crowded earns nothing: 2/7.
  - "Crowded longs underperform" is, in this sample, "uncrowded coins outperform".
- **It is slow.** The turnover is 0.09 of capital a day, a holding of about 11 days.
  - Fees barely matter: taker +0.076 % against maker +0.082 %.
  - A one-day delay does not hurt (Calmar 1.21).
  - The edge is not a race that whales win in minutes.
- **It diversifies E5.**
  - The day correlation is only +0.37.
  - The mix cuts the max drawdown from 27.8 % to 17.9 % and the worst month from -19 % to -13 %.
- FUND is weak as a book (4/7) and its turnover is 20 times higher, so it adds nothing.

## Caveats
- TOP_LS was chosen by an IC screen on these same fold windows. 2022 is its only unscreened year: positive, CI just
  above 0.
- The price is the open-interest value per contract (a 5-minute mark), not a traded close. Fills are assumed at that
  mark.
- 23 coins, with K = 3 per side: each position is 17 % of capital.
