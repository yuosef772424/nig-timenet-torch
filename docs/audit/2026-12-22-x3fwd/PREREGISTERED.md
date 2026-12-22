# Round X3FWD (2026-12-22, written before the period was computed): the crowding book X3, read once on data nobody has read it on

Owner 2026-12-22: "you have all the permissions, do what is needed", in answer to the question whether X3 should be read once
on this period (IDEAS row X3FWD). Source: `docs/results/x3-crowd-book-001.md`.

- **Frozen:** the code of `docs/audit/2026-12-06-mx-real-4h/readers/x3_crowd_book.py::book` and the signal of
  `docs/audit/2026-12-08-external-features/screen_x1.py::coin_frame`, imported, not rewritten: 23 coins, K 3, buffer 6, lag
  one bar, maker 0.0002 a side.
- **Window:** 2026-06-24 00:00 .. 2026-12-21 20:00 (181 days). It is read once. Nothing about the book changes afterwards on
  the strength of this window.
- **Gate:** the script first repeats the seven old folds. It stops without printing the new window unless they give +0.082 % a
  day and a Calmar of 1.00.
- **A gap in the source:** the old P&L does not charge funding, and the book holds about 11 days. Both lines are
  printed, for the old folds and the new window: (a) as judged then, (b) with every funding payment between two bars.
- **Funding of December 2026** is not in the archive yet (monthly files). Its bars are charged each coin's mean rate over the
  180 bars before 2026-12-01.
- **Verdict on line (b):**
  - CONFIRMED: day mean above 0 and the block CI90 above 0;
  - REFUTED: day mean not above 0;
  - UNDECIDED: anything else.
- **Power, said before:** the old CI90 is about +-0.06 on 1260 days, so about +-0.15 on 181 days. A true +0.08 will most likely
  read UNDECIDED. One window cannot make this book fit for money; it can only speak against it.
- Printed, counted for nothing: taker cost, the two legs, the largest coin, the months. The sealed coins stay closed.
- This window is part of the holdout of Rounds HF1 and XS1. Reading X3 on it computes nothing about their arms.

Lead's expectation: line (b) between -0.05 and +0.10; one chance in five of CONFIRMED, one in three of REFUTED.
