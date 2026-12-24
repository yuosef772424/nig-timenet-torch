# Round MASTERENS, step 1: the mean of four new MASTER trainings pays on 2022-24 and on 2024-26. All registered rules pass; the exam is closed

Pre-registration: `docs/audit/2026-12-22-masterens/PREREGISTERED.md`, written before any of the four trainings ran. Seeds 2 to 5, 64 quarters, trained 2026-12-22 and
2026-12-23 on the owner's Colab (L4, then three T4s with the same market data, checked by fingerprint). Reader: `lab/xs/xs_ens.py`, run once.

Status: STEP 1 PASSES. This is not proof: MASTER was chosen because two earlier seeds had earned on these same years. Only the exam is unseen data.

Failure reading: not applicable (the arm passed every registered rule of this step)

## Registered rules
About 197 coins a day, long and short 10 %, beta-neutral, 5 days as overlapping fifths, 0.08 % a side and funding charged. Net in % a day of capital.

| | net | CI90 | Sharpe | max DD % | quarters above 0 |
|---|---|---|---|---|---|
| 2022-07 .. 2024-06 | +0.041 | 0.006, 0.077 | 1.33 | 6.7 | 7 / 8 |
| 2024-07 .. 2026-06 | +0.064 | 0.022, 0.108 | 1.67 | 12.3 | 7 / 8 |
| four years | **+0.053** | **0.026, 0.081** | **1.51** | 12.3 | **14 / 16** |
| best reference, four years (MOM30) | +0.036 | -0.014, 0.084 | 0.64 | 33.7 | 9 / 16 |

All nine rules pass: both spans above 0; +0.035 at 0.15 % a side; CI above 0; 14 quarters of the 11 needed; Sharpe above every reference; every mean without one seed
above 0 on both spans (lowest +0.041); beta +0.017; top coin 6.7 % of the sum; liquid half +0.040. Each single seed also has a CI above 0 over the four years (+0.046 to
+0.054), so the mean is steadier evidence but not a larger profit than one training.

## Doubts looked at afterwards (`readers/doubts.py`, not registered)
- **Timing:** entered one day late it still earns +0.049, two days +0.045, three days +0.034. The entry hour is not where the profit is.
- **Few days:** without its best 5, 10 and 20 days of 1460: +0.040, +0.032, +0.019.
- **Sides:** before cost the long leg gives +0.044 and the short leg +0.029, but in turns: longs in 2023 and 2024, shorts in 2022, 2025 and 2026. Neither works alone every year.
- **Years:** +8.2 (half of 2022), +10.8, +27.7, +12.7, +17.7 (half of 2026) % of capital, simple sums.
- **Cost:** break-even near 0.29 % a side; at 0.20 % +0.023 is left.
- **Weak spots:** the middle third by turnover earns only +0.008; days when the market falls give -0.016 against +0.114 when it rises, although beta is near 0; 2025Q4 lost
  10.3 %, mostly on small coins that jumped (PIPPIN -3.9, HIPPO -2.7) and one day of -3.3 %.
- **Chance:** 20 random smooth signals through the same book: mean -0.028, best -0.003.

## The exam would miss a real edge
`readers/exam_power.py`, 60 random sets of 183 unsealed coins in the place of the sealed ones (about 40 tradable a day), four years:

| share a side | model: net above 0 | model: CI90 above 0 | random signal: net above 0 | random signal: CI90 above 0 |
|---|---|---|---|---|
| 10 %, as registered (4 coins) | 93 % | 30 % | 20 % | 0 % |
| 20 % (8 coins) | 100 % | 52 % | 10 % | 0 % |
| 30 % | 98 % | 55 % | 5 % | 0 % |

So the registered pass rule fails a real edge of this size seven times in ten. Amendment 1 of the pre-registration proposes the repair, before anything sealed is opened.
The sets overlap and share the same four years, so these shares are a guide and not exact.

## Next
The owner decides on the exam. Whatever it says: SQUEEZE (the jumps in the short leg) and the difference between rising and falling days are the open weaknesses.
