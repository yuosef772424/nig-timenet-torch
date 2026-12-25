# Round NEXT1 (2026-12-25, before any number of its training): `many` told to order the coins by the next day alone

The owner's request of 2026-12-25, after Round MEAN5: the same test with the order of the next day only.

- **Arm** `many_next` (`lab/arch/arch_nets.py`): `many` with one change, the target: the move from the entry to the price one day later, in place of five. The rows, the purge, the loss, the batches and the net stay.
- **Trained** with seeds 0 to 3 on all 16 quarters, on the lent L4 whose inputs carry the local fingerprints. Read once, when all 64 files are there, against `many` with the same seeds.
- **Verdict**, in the same five-day book: HELPS if its net is above `many`'s on 2022-24 and on 2024-26 and the CI95 of the change over four years is above 0; above on both only: LIKELY; else NO GAIN SHOWN.
- **Beside, not judged:** the one-day book (all of the book is renewed each day), which is the one its target speaks of, for `many_next`, `many` and MASTER, before and after cost; the rank IC with the move after 1 to 5 days; jump
  part, volatility, trimmed trades.
- Expected by the lead: no gain. `many` orders one day at a rank IC of 0.030 and 0.061 and five days at 0.055 and 0.087 (`docs/results/mean5-001.md`), and a one-day book pays about five times the fees.

These days have been read many times: even HELPS is a candidate for new days and no proof. 2026-07 on and the sealed coins stay closed.

## Amendment (02:13 UTC, nothing read)
The lent card went away at about 01:44 UTC with 20 of the 64 files done and none fetched. The round trains anew on this session's CPU. Four seeds would take over an hour there, so, as in Round MEAN5's first plan, seeds 0 and 1
go first (32 files, read once against `many` with the same two seeds). If the net is not above `many`'s on 2022-24 AND on 2024-26, the verdict is NO GAIN SHOWN and the round ends. If it is above on both, seeds 2 and 3 follow and
the four-seed rule above decides.
