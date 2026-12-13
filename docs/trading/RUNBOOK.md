# Trading bot runbook (E5 on Binance USD-M futures)

Code: `src/nig_timenet_torch/trade/`.
- `bot.py`: the loop.
- `signals.py`: candles, features and the ensemble.
- `book.py`: the E5 book.
- `execution.py`: orders.
- `binance.py`: the REST client.
- `export.py`: the model folder.

Evidence for the model: `docs/results/live-001.md` (Round LIVE: FAIL) and `docs/results/seal-001.md` (Round SEAL:
FAIL, -0.35 % a day on 2026-10-01 .. 12-11). **The lead recommends no money: paper mode only.**

## What the bot does, once per closed 4 h bar (00, 04, 08, 12, 16, 20 UTC)

1. **Candles.** It updates the 23 training coins' closed 1 h candles (a local cache of 400 days). The candles of a
   4 h bar that has not closed are not used: at 11:35 the newest bar is 04:00-08:00.
2. **Features.** It builds the model inputs with the training data code (`data.build.build_live`).
3. **Signal.** It runs the 8 seeds and averages the decision margin p_long − p_short and the difficulty.
4. **This bar's trades (the E5 book).**
   - Long the coin with the highest margin (if > 0) and short the coin with the lowest (if < 0).
   - Size: w = clip(s_ref / s, 0.2, 5), where s = exp(difficulty) and s_ref is the trailing 30-day mean of s.
   - A leg is `base_notional` × w USDT. It is at least the symbol's exchange minimum × 1.05 and at most `max_leg`.
   - A coin whose exchange minimum is above `max_leg` is not traded (BTC's minimum is about 100 USDT).
5. **Netting.** Each bar's trades are a cohort, held 5 bars (20 h). The open cohorts are netted into one target
   position per coin.
6. **Leverage.** It sets the lowest leverage at which the gross target needs at most 50 % of the equity as margin
   (cross margin, capped by `max_leverage` and by each coin's own maximum).
7. **Orders.**
   - Reducing orders go first, then opening ones.
   - Each is a post-only limit at the best bid / ask, re-quoted every 45 s.
   - After 15 min, what is left goes at market (`taker_fallback`).
8. **Journal.** Everything is appended to `bot_journal.jsonl`. The memory (open cohorts, start equity) is in
   `bot_state.json`.
9. **Kill switch.** If the equity falls below 50 % of the start equity, it closes every position and stops
   (`halted` in the state file).

## Leverage and exposure (corrected 2026-12-12)

- **Margin mode.** The bot uses cross margin. There, the account is liquidated as a whole when its margin balance
  falls below the total maintenance margin. That is a fraction of the notional set by each coin's first leverage
  bracket, and it does not depend on the leverage setting. The setting only fixes the initial margin, so it caps how
  much the bot can open.
- **A correction.** An earlier version of this section said that maximum leverage liquidates a leg after a 1-2 %
  move. That holds for isolated margin only; the bot uses cross margin.
- **Maximum leverage is allowed.** `--set max_leverage=125` is clamped to each coin's maximum. The bot still sets
  the lowest leverage that fits the gross, and setting the cap high adds no liquidation risk in cross margin.
- **What carries the risk** is the gross exposure over the equity, and with 10 USDT the exchange minimums force it:
  - Each leg is at least about 5.25 USDT.
  - Five overlapping cohorts of two legs give 50-60 USDT of gross at the minimum size, 5-6 times the equity.
  - With model sizes (w up to 5, a leg up to `max_leg`) the gross reaches about 10 times the equity. The bot does
    not add a cohort beyond `margin_use` × `max_leverage` × equity.
- **What that means for 10 USDT.**
  - Per unit of capital, the backtest's worst drawdown was 25-33 % on folds 0-6, and fold 7 lost 25 % in September.
  - At 5-6 times the equity that is more than the account, so the kill switch (50 % of the start equity) would have
    fired.
  - The 10-USDT run is therefore an execution test, not an investment.
- **The lowest exposure.** `docs/trading/bot-10usdt.json` turns model sizes off and puts every leg at the minimum
  (`base_notional` 5.5). `max_leg` 22 keeps ETH (minimum 20 USDT) and drops BTC (minimum about 100 USDT).

## Server setup (Linux, Python 3.13)

```bash
git clone <this repo> && cd nig-timenet-torch
python3.13 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[data]"
# the model folder (ensemble.json + seed_0..seed_7), copied from Drive:
#   MyDrive/crypto/nig_timenet_runs/live_model/<name>  ->  ./model
```

### Binance account

- USD-M futures enabled.
- **One-way** position mode.
- An API key with "Enable Futures" only: **no withdrawals**, restricted to the server's IP.
- The futures API refuses some countries (HTTP 451): the server must be in an allowed location.

### Keys

Keys go only in the environment, never in a file in the repository:

```bash
export BINANCE_API_KEY=...      # e.g. from a root-only file sourced by the service
export BINANCE_API_SECRET=...
```

## Run, in this order

1. **Paper (no key, no money).** Real prices, simulated maker fills. Let it run some days and read the journal:

   ```bash
   python -m nig_timenet_torch.trade.bot --mode paper --once      # one bar now, to check it works
   python -m nig_timenet_torch.trade.bot --mode paper --loop      # or cron, see below
   ```

2. **Testnet** (testnet.binancefuture.com keys). This checks the order flow: filters, post-only, re-quotes.

   ```bash
   python -m nig_timenet_torch.trade.bot --mode testnet --once
   ```

3. **Live with 10 USDT.** Both switches are needed:

   ```bash
   NIG_TRADE_LIVE=yes python -m nig_timenet_torch.trade.bot --config docs/trading/bot-10usdt.json --mode live --loop
   ```

### Cron instead of `--loop`

Two minutes after each bar close:

```
2 0,4,8,12,16,20 * * * cd /srv/nig-timenet-torch && . .venv/bin/activate && . /root/binance.env && NIG_TRADE_LIVE=yes python -m nig_timenet_torch.trade.bot --mode live --once >> bot.log 2>&1
```

### Settings

Settings can be given in a JSON file (`--config bot.json`) or one at a time (`--set name=value`). The fields are
`BotConfig` in `trade/bot.py`:
- `base_notional` (6)
- `max_leg` (30)
- `max_leverage` (20)
- `margin_use` (0.5)
- `kill_frac` (0.5)
- `use_model_size` (true)
- `taker_fallback` (true)
- `maker_deadline_s` (900)

## Known gaps (read before money)

- **Backtest scope.** The edge is small and was measured at maker cost. Funding payments (two or three per 20 h hold)
  are not in the backtest.
- **Checked on 2026-12-12 (Colab, paper mode, the production model).** One cycle runs end to end in about 20 s on
  real futures candles: 23 coins, 8 seeds, the decision, two paper fills, and the "already traded" skip. The testnet
  answers the public calls and its symbol rules parse. The live API answers HTTP 451 from some locations (this
  project's cloud container was refused; Colab was served).
- **Fills.** The paper venue fills every order at the mark price. Real post-only orders can miss, and the taker
  fallback then costs 0.05 % a side.
- **Market exposure.** With 10 USDT the legs are near the exchange minimum. Model sizes below 1 are floored at the
  minimum, so the long and short legs are not always equal: some market exposure remains.
- **Universe.** The features read all 23 training coins. If one is delisted or its candles fail, the bot gives no
  signal for that bar (by design).
- **Model age.** The model is frozen at its training end (2026-09-14). The backtest folds were each used for the
  180 days after their training end. Retrain at least every 6 months (the production job with a later window).
- **The sealed period** (2026-10-01 onward) was read once in Round SEAL. The model lost there.
