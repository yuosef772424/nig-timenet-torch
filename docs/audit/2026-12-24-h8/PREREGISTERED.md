# Round H8 (2026-12-24 02:07 UTC, before any number): the best model on 4 h candles with an 8 h target

Asked by the owner on 2026-12-24: train the best model we have on 4 h data for the next 8 hours.

## Data and target (`lab/xs/xs_h8.py`)
- The 747 open coins, the daily universe, days before 2026-07-01. The 158 features are computed on 4 h candles (windows of 5 to 60 candles, 20 hours to 10 days).
- A decision at 00:00, 08:00 and 16:00 UTC from candles closed by then, traded at the open of the next candle, which is the same moment. That is kind to the model: a real order comes a
  little later. A second table trades four hours later, which is hard on it. Target: the return of the next 8 hours, z-scored among the coins of that moment.
- Book as before: 10 % a side, beta-neutral, 60 days for volatility and beta, 0.08 % a side, funding. Held 8, 24, 48 or 120 hours (overlapping parts).

## The worry
With a full change of the book every 8 hours the cost is about 0.05 to 0.1 % of capital a day, as much as the best daily model earns after cost. Earlier 8 h work on 23 to 60 coins
lost to the cost each time (`docs/results/m3-local-001.md`, `docs/results/independent-review-001.md`).

## Gate, on the CPU, before any GPU hour
A ridge on the same inputs. On daily data MASTER earns K times the ridge's gross; K is measured with the same book over the same four years. H8 trains if, for at least one of the four
holding times, K x the ridge's gross is above the cost plus 0.02 a day over the four years, and above the cost on 2022-24 and on 2024-26 each. If not, no GPU round for this target,
and the owner gets the reason and an alternative.

## If the gate opens
MASTER without attention between coins (`docs/results/nocoins-001.md`: as good, and lighter), loss and stop rule unchanged, eight steps of 8 h, 16 quarters, seeds 2 to 5. Futility look after
the first seed: stop if its net is at or below 0 on either span at every holding time that passed the gate. The holding time is the one with the best K x gross less cost in the gate, fixed
before training. The nine rules of MASTERENS and the paired net against daily MASTER are written down before the start.

## Expected
Gate opens 35 %. If it does, H8 beats daily MASTER after cost 15 %.

## Gate, read 2026-12-24 02:22 UTC: CLOSED
K = 1.82. No holding time meets the rule (`gate.txt`, `docs/results/h8-gate-001.md`). No GPU round for the 8 h target.

## Second gate (02:24 UTC, before its number): the same 4 h inputs, the 5-day target of the daily models
Row, inputs, universe and book as above, held 120 hours; only the ridge's target changes (`xs_h8.py ROOT --five-days`). It opens a GPU round if the ridge's gross over the four years, held
120 hours, is at least that of the daily ridge (0.045 a day) both with the kind price and with the price four hours later. Expected: opens 25 %.

## Second gate, read 2026-12-24 02:35 UTC: CLOSED
Held 120 hours the ridge's gross is 0.043 (kind price) and 0.044 (four hours later); 0.045 was asked. On 2024-26 it is 0.015 and 0.019. No GPU round.
