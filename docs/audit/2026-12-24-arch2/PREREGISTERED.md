# Round ARCH2 (2026-12-24, before any number of its trainings): three cures for the lean of `many`

Why: `docs/results/arch-001.md`. `many` (16 shared members, last day) ranks the coins better than MASTER on 2024-26 and earns less there, because it leans against volatility and loses to the coins that jump.
Everything but the net and, in one arm, its learning rate stays as in Round ARCH.

## Arms, each `many` with one change (`lab/arch/arch_nets.py`)
- `many_lr`: three times the learning rate (3e-4). The small net may be stopped early.
- `many_vol`: the score has no linear part in the day's volatility rank, inside the network, in training and in use.
- `many_two`: members 1 to 8 read the last day, 9 to 16 all eight days.

## Stage A
`many` and the three, seeds 0 to 3, all 16 quarters, on the two T4. 2022-24 cannot show the jumps, so 2024-26 must be read here too: **from this round on it is a span that chooses, and no longer judges.**
- An arm goes on when its net is above `many`'s on 2022-24 AND on 2024-26. The finalist is the one with the highest net over four years. None: the round ends here.
- Reported beside: the jump part and the rank correlation with volatility (did the cure do what it is named for?), and MASTER with the same linear part taken out of its frozen scores (known before: about
  +0.073 over four years), since `many_vol` must be compared with a MASTER treated alike.

## Stage B, once
The finalist with fresh seeds 20 to 23, 16 quarters, against MASTER.
- **ABOVE MASTER ON READ DAYS:** net and Sharpe above MASTER's on 2022-24, on 2024-26 and over the four years, and the nine rules of `xs_ens.py` pass. For `many_vol` also above MASTER without its linear part
  over the four years; if not, the gain is the treatment's and not the architecture's.
- **LEVEL:** the nine rules pass and one of the above does not hold. **WORSE:** a rule fails.

## What this cannot show
Seeds are fresh, the days are not: three arms are chosen on the days that judge them. Even ABOVE is a candidate for a paper book and no proof. The sealed coins and the days from 2026-07-01 on stay closed.

## Device and futility look (22:45 UTC, before any training)
The Kaggle machine went away before the round started, so stage A trains on this session's CPU, about five hours in place of half an hour. Seeds 0 and 1 first. **Look**, once both have all 16
quarters: an arm whose two-seed net is under `many`'s on both halves stops; if all three stop, the round ends. The look never passes an arm. If a card comes back, what is finished stays unread and all of
stage A trains there from the start, so that the arms share a device.

22:53 UTC: the owner's Kaggle machine is back, the inputs carry the same fingerprints; stage A trains there from the start and the CPU's part is set aside unread. With half an hour to go the look falls away.
