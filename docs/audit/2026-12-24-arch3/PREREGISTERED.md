# Round ARCH3 (2026-12-24 23:28 UTC, before any training of its seeds): `many_vol` again with fresh seeds

**Chosen after looking.** Round ARCH2 ended without a finalist by its own rule: every arm had to be above `many` on both halves, and all three were under it on 2022-24. One of them, `many_vol` (16 shared
members on the last day, a score without a linear part in the day's volatility rank), was nevertheless above MASTER on both halves with every seed (`docs/audit/2026-12-24-arch2/reading_a.txt`). The rule of
ARCH2 is not changed; this is a new round on a hypothesis which the same days suggested.

## The run
`many_vol`, seeds 20 to 23, 16 quarters, nothing else changed, on the two Kaggle machines (same input fingerprints). Read once.

## Verdict
- **ABOVE MASTER ON READ DAYS:** net and Sharpe above MASTER's on 2022-24, on 2024-26 and over the four years; the nine rules of `xs_ens.py` pass; net over four years above that of MASTER with the same
  linear part taken out of its scores (+0.073).
- **THE TREATMENT'S GAIN:** as above but not above that treated MASTER: the gain is the neutral score's, and any model would have it.
- **LEVEL** or **WORSE** as in ARCH2 otherwise.
- **PROVEN ON THESE DAYS** is added only if the paired CI95 against MASTER over the four years is above 0.

## What it can and cannot show
Fresh seeds answer the luck of the training. They do not answer the days: four rounds of arms were read on them today, and the seeds of ARCH2 lay close together, so a similar number is expected and is no
new evidence about the market. Whatever the verdict, only a paper book on new days, or an exam the owner agrees to, can show that it earns.
