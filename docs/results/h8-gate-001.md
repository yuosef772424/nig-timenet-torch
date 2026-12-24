# H8: 4 h candles with an 8 h target. The signal is there and the cost is larger. No training

Pre-registration: `docs/audit/2026-12-24-h8/PREREGISTERED.md`. Table: `docs/audit/2026-12-24-h8/gate.txt`. Read once on 2026-12-24 02:22 UTC. Open coins, 2022-07 .. 2026-06.

Status: GATE CLOSED, by the registered rule. The training code is ready and tested (`lab/xs/xs_master.py --h8`), and no GPU round is run.

Failure reading: not applicable (a gate on a ridge; no model was trained).

## The numbers
Per cent of capital a day, 10 % a side, 0.08 % a side. "Best model" is the ridge's gross times 1.82, the advantage of MASTER over the ridge on daily data.

| held | ridge gross | best model, gross (guess) | cost | funding | best model, net (guess) |
|---|---|---|---|---|---|
| 8 h | 0.152 | 0.277 | 0.283 | -0.032 | **-0.04** |
| 24 h | 0.050 | 0.091 | 0.114 | -0.027 | **-0.05** |
| 48 h | 0.029 | 0.053 | 0.060 | -0.021 | **-0.03** |
| 120 h | 0.023 | 0.042 | 0.025 | -0.015 | **+0.00** |
| daily MASTER, for comparison | | 0.082 | 0.020 | -0.009 | **+0.053** |

## What it means
- An 8 h forecast works: rank IC 0.045, and the ridge earns 0.15 a day before cost, three times the daily ridge. It fades within a day, so it must be traded three times a day, and that costs 0.28.
- It weakens: 0.206 on 2022-24, 0.099 on 2024-26.
- It is fragile. Traded four hours later the gross falls from 0.152 to 0.062. Part of the kind number is a price no order gets.
- The closest call is 120 hours: it missed the bar by 0.003, and after funding nothing would be left.

## The same inputs with the 5-day target
Also closed: gross 0.043 a day with the kind price and 0.044 four hours later, where the daily ridge has 0.045 and that was the bar. The rank IC is higher than the daily ridge's (0.062
against 0.048) and the profit is not: 0.072 on 2022-24, 0.015 on 2024-26. Faster candles do not improve the slow forecast.

## What could change the answer
- Orders that wait in the book (maker, about 0.02 % a side) would cut the cost to about 0.07. Whether they are filled, and against whom, needs minute or trade data; 4 h candles cannot tell.
- H8TIMING: use the 8 h forecast to choose WHEN the daily model's trades are made. Those trades are paid for already, so the forecast costs nothing extra.
