# Battery on H8TRAIN at two fees (the owner's order, 2026-12-24)

The model: `h8train-001`, MASTER without attention between coins, 4 h candles, the next 8 hours, seed 2, 16 quarters. Its money table was read before (`docs/results/h8train-001.md`), so
the outcome at the usual fee is known. New here: the check of the model itself, the fee of 0, the fifteen checks, the fill.

- **Fees:** 0, and 0.16 % for one whole trade (0.08 % to open and 0.08 % to close, the battery's own default). Funding is charged in both.
- **Books, both judged as they are:** `8 h` (all new every 8 hours) and `band` (a coin leaves when it falls out of the best 30 %). 10 % a side, beta-neutral.
- **Checks:** those of battery v2 (`docs/audit/2026-12-24-xs-battery/PREREGISTERED.md`) with these changes: 4 = still above 0 with 0.02 % a side MORE than the fee asked; 5 = the same positions
  one candle (4 h) later keep half; 9 and 13 = random signals of the same turnover on the same 8 h rows; 10 = REV 8 h, REV 24 h, MOM 30 d, LOWVOL, CARRY and the basket; 11 = 5 % and 20 % a side, and
  hold 16 h and 24 h (`8 h`) or 20 % and 40 % to stay (`band`); 12 cannot be tested with one seed and is left out, so 14 checks. SOLID all, PROMISING 11 or more, WEAK otherwise.
- **The model itself:** the saved weights must give the saved scores again; features and universe must not change when the data end at the moment of the decision; labels against raw prices.
- **The fill (information):** the kind price is the open at the very moment of the decision. Also: the mean price paid in the first 15 minutes and in the first hour, and the price one hour later
  (Binance 15 min futures candles).
- A pass at fee 0 is not a reason to trade: nobody trades at 0 without waiting orders, and those are not modelled.
