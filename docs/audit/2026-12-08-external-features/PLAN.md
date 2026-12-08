# External features and the input set (owner 2026-12-08)

## The owner's decisions
- **Keep:**
  - the cross-asset channels: MKT_CORR_20, MKT_CORR_60, MKT_BETA_20, MKT_BREADTH_24, MOM_ORTH_NATR;
  - RSI_14;
  - Stochastic, which is not in the current set and is to be added (STOCHk / STOCHd 14, 3, 3).
- **The rest of the indicators:** the lead may drop or add them. The candidates for removal, being lagging and smoothed
  over 14 to 50 bars, are DMP_14, DMN_14, MFI_14, POS_50 and BBB_20_2.0.
- **Add inputs that are not derived from the coin's own candles:**
  - per coin: funding rate, open interest change, top-trader and global long / short ratios, taker buy / sell volume
    ratio (data.binance.vision, `fetch_vision.py`);
  - market-wide: mean funding, total OI change, cross-sectional dispersion.

## The owner's question: merge candles from several exchanges
**Reading (lead):** merged candles do not replace the traded venue's candles. They add features beside them.
- **Why not replace.** The labels and the P&L must be the prices of the venue we trade on (Binance USD-M):
  - a composite price cannot be traded;
  - slippage happens in that venue's own book.
- **What other venues add, as features:**
  - the venue's share of total volume, a liquidity proxy for sizing and for choosing coins;
  - the cross-venue premium (for example Coinbase spot against Binance perp, a known flow signal);
  - the cross-venue funding spread.
- **Reachable from this container (2026-12-08):**
  - public.bybit.com (bulk trade history);
  - OKX REST history-candles;
  - Coinbase REST candles.
  - api.bybit.com is refused (403).
- **Slippage control needs more than candles.** It needs book depth or a liquidity estimate:
  - Corwin-Schultz spread from high / low;
  - Amihud illiquidity, |return| / volume;
  - after these, the paper-trading test, which is the measure that counts.
- **Order:**
  1. funding / OI screen;
  2. input-set change (drop lagging, add Stochastic) as its own arm;
  3. cross-venue features, after (1) and (2) are read.
