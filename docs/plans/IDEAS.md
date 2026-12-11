# Ideas register: every idea, run or not, so that no review loses one

Owner (2026-12-11, standing): record every idea, including those that need training and those set aside for now, so
that any review finds it. One row per idea. An idea leaves the open table only when a round has answered it, and then it
moves to "Answered" with its verdict and results note. It is never deleted.

Columns:
- **id**: a short name.
- **idea**: one line.
- **why**: the evidence or the note it comes from.
- **needs**: `book` (a reading of saved outputs), `train` (GPU training) or `code` (code before either).
- **cost**: rough GPU hours or "CPU minutes".
- **status**: open / pre-registered / running.
- **source**: who proposed it and when.

Harvest of older notes: the "Next hypotheses" sections of `docs/results/*.md` written before 2026-12-11 are being
collected into the open table. Rows from that harvest carry the note as their source.

## Open

| id | idea | why | needs | cost | status | source |
|---|---|---|---|---|---|---|
| SZ | Size E5's trades toward the payoff (unit / sigma rank / low-confidence rank) instead of 1 / difficulty | cs-hl-001: the edge is in low-confidence, volatile trades; today's size favours calm rows | book | CPU minutes | running (Round SZ) | lead + owner 2026-12-11 |
| OCONF | O_confidence as a book: only the low-confidence half of E5 (same SR as E5, half the trades, half the cost) | cs-hl-001 printed lines | book | CPU minutes | open | lead 2026-12-11 |
| PAYCONF | Train the confidence head on "was the trade paid after cost" instead of "was the direction right" | cs-hl-001: confidence predicts hits, not payoff (win / loss falls as confidence rises) | code + train | 1 fold x 3 seeds about 0.5 h T4 | open | lead 2026-12-11 |
| VREX | V-REx: day / regime environments, penalty on the variance of the per-environment risk | the owner's "loss per day"; `docs/plans/2026-12-11-vrex-design.md` | code + train | CPU tests, then 1 fold x 3 seeds | open (designed, owner: code later) | owner + lead 2026-12-11 |
| WDREAL | A real weight-decay arm: lr x wd about 1e-4 a step (wd about 1.0 at lr 1e-4, or decay excluding norms and biases) | fw-001: wd 1e-2 was inert (WD equals FULL on fold 0 to 1e-3) | train | 1 fold x 3 seeds about 0.5 h T4 | open | lead 2026-12-11 |
| SOLO8 | Eight solo seeds (8-15) of plain Y365 against WD: does a shared batch order change the ensemble? | fw-001: the two eight-seed draws differ by SR 0.024 | train | 7 folds x 8 seeds about 4 h T4 | open | lead 2026-12-11 |
| BAR2 | Judge arms against BOTH eight-seed draws (e8, WD), or their mean, instead of e8 alone | fw-001: the draw-to-draw gap (0.024) is larger than the +0.010 bar | rule | none | open (proposed to the owner) | lead 2026-12-11 |
| E5L2 | E5L (the long leg, basket-hedged) on the next adopted model, judged on SR and maxDD; with the basket leg at taker | e5l-001: PROMISING; maxDD down 25-42 % on every arm | book | CPU minutes | open | lead 2026-12-11 |
| ADD7 | ADDSTD (window std as an extra input) on 7 folds x 3 seeds | add round: PROMISING on 3 folds (SR 0.103 against 0.042); fold 4 undecided | train | about 3 h T4 | open | owner + lead 2026-12-11 |
| ADDRMS-STAB | ADDSTDRMS on 7 folds: does rms's seed agreement (gap 0.0067 against 0.026) hold? Judge on the seed spread | add-001 | train | about 3 h T4 | open | lead 2026-12-11 |
| ADD-F4 | Fold 4 of ADDSTD / ADDSTDRMS by sample: the coins and days of the loss against the reference's small win | add-001 | book | CPU minutes | open | lead 2026-12-11 |
| HLBASE | High / low heads against a fair baseline (the coin's trailing realised range) | cs-hl-001: the sigma baseline was in risk-scaled units | book | CPU minutes | open | lead 2026-12-11 |
| HLTRAIN | Does training WITH the high / low targets help the close? An arm without them | cs-hl-001 / Round HL: not testable without training | train | 1 fold x 3 seeds | open | owner 2026-12-11 |
| SELMET | Choose the best epoch by VAL E5 profit instead of VAL rank IC | R3 had the best IC and lost the book; the selection metric differs from the judged one | code + train | 1 fold x 3 seeds | open | lead 2026-12-11 |
| DAYLOSS | A loss on the day / portfolio level (differentiable top-k book P&L, or a drawdown penalty) | every loss so far is per row; the instability is across days, folds and seeds | code + train | CPU tests, then 1 fold | open | lead 2026-12-11 |
| GRU710 | Refill the GRU7 out folders of folds 5-6 (deleted when Drive was full; read before deletion) | handoff 2026-12-11 | train | about 1 h T4 | open (owner decision) | lead 2026-12-11 |
| COINX | Per-coin expert routing (route by coin, not by market state) | XE: routing by market state cannot separate coins | code + train | open | open (owner decision: before or after V-REx) | owner 2026-12-11 |
| WTA | Read the WTA arm (winner-takes-all experts) | trained, not read; L4 tomorrow | book | CPU minutes | open | handoff 2026-12-11 |

## Answered

| id | idea | verdict | note |
|---|---|---|---|
| CS | Keep the confident / low-sigma / low-epistemic / low-aleatoric half of E5 | FAIL (5 measures, the seeds agree) | `docs/results/cs-hl-001.md` |
| HLASYM | Keep E5 trades whose predicted high / low lean to the side | FAIL | `docs/results/cs-hl-001.md` |
| FULL | Lift the 100 k row cap | PASS against e8, but not above its own control (WD) | `docs/results/fw-001.md` |
| WD | Weight decay 1e-2 | PASS by the letter, but the decay was inert | `docs/results/fw-001.md` |
| E5L | The long leg alone, basket-hedged | PROMISING | `docs/results/e5l-001.md` |
| ADDSTD | Window std as an extra input (3 folds x 3 seeds) | PROMISING (fold 4 undecided) | `docs/results/add-001.md` |
| ADDSTDRMS | Window std + rms as extra inputs (3 folds x 3 seeds) | PROMISING by the letter (all 3 seeds lose fold 4) | `docs/results/add-001.md` |
| WSTD7 | Per-window std normalisation, 7 folds | FAIL | `docs/results/wstd7-001.md` |
| S8 | Train on every 8th timestamp | did not hold on fresh seeds (Calmar 2.08 -> 0.63) | `docs/results/mx-real-4h-019.md` |
