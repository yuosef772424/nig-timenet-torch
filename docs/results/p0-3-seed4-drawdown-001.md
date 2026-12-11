# P0-3: seed 4's 56 % drawdown is a market period every seed lost in (Feb-Sep 2025), plus seed 4's own losses in March and June; the four-seed ensemble lost 9 % there

Pre-registration: `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`, "Round P0-3" (2026-12-11 about 00:48 UTC, before it ran; committed with the results; before it
ran; a description, no rule).
Status: FINAL (description).

Runs: a scratch script (not in the repo) on the T4 runtime over `logs_night/se_*_days.parquet` and the netted texts
(E5 maker, per capital, as combo.py); output `logs_night/p03_s4dd.txt`.

## Pre-registered rules
None: a description. Its question: are seed 4's losses its own (an ensemble fixes them) or the market's (it does not)?
The answer is both.

| E5 maker, 2025-02-06 -> 2025-09-13 (s4's peak to trough) | s0 | s1 | s2 | s3 | s4 | s5 | q0123 |
|---|---|---|---|---|---|---|---|
| sum per capital | -23.6 % | -9.0 % | -22.7 % | -19.9 % | -55.4 % | -32.4 % | -9.2 % |

- s3 and s5 have their drawdown peak on the same day (2025-02-06 / 07), and s0 its trough on the same day (09-13).
- By month, Feb, Aug and Sep 2025 are negative for every seed. March (s4 -14.0 % against -3.0 to -7.6 %) and June
  (s4 -9.6 % against -4.1 to +7.6 %) are s4's own.

## What the model learned
The edge is the same across seeds, but each seed takes its own extra bets in a quiet regime. In this window the day
correlation of s4 with the mean of the other five falls to 0.70 (0.93 outside it).

## Where it is right and where it fails
- It fails on a few shared tail days. s4's 10 worst days in the window carry 91 % of its window loss. On them the other
  five seeds lose about as much (s4 -7.7 % against -6.3 % on 2025-08-22; -6.9 % against -5.9 % on 2025-08-07).
- The ensemble removes the seed-specific part: q0123 lost 9.2 % over the window, against 9-32 % for single seeds.
- The ensemble does not remove the shared tail days: q0123 -5.5 % on 08-22 and -6.7 % on 08-07.

## The samples it failed on
Single days with a loss of 3-8 % of capital, shared by all seeds: 2025-02-20, 03-19, 07-02, 08-07, 08-12, 08-22,
09-05. One day is s4's alone: 2025-03-26 (s4 -3.7 % while the others gained 0.7 %).

## Bias
The window is chosen from s4's own curve, so its sum overstates s4 against the others. The months table does not
depend on that choice.

## Selective use
None tested. The candidate is a guard on shared shock days: whether those days are market-wide moves against one leg
(a squeeze of the short leg) is not read yet.

## Why it failed
Two causes:
1. Seed variance in a regime where the edge is weak. The ensemble fixes this one.
2. Shared tail days that are a property of the book. The ensemble does not fix them: they set the floor of the
   ensemble's drawdown (q0123 maxDD 27.8 %, 2026-02-12 -> 04-16).

## Next hypotheses
1. Read the shared tail days with c1d_sides: which leg lost, the market move that day, and whether it was predictable
   one bar before (market NATR, funding, breadth).
2. If one leg loses on market-wide jumps, a book-level guard (a smaller short leg after a breadth jump, or a
   volatility target on the market, not on the book) is the next selection rule. It is judged at the DSR bar of P0-1.
3. Round SE already answers the seed part: the standard model is an ensemble.
