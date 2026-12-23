# nig-timenet-torch

**A probabilistic deep-learning model for crypto markets, built so its claims can be trusted.**

[![ci](https://github.com/yuosef772424/nig-timenet-torch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yuosef772424/nig-timenet-torch/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c)

The model predicts the next close, high and low of many coins at once. It also says how sure it is: each head outputs
a full predictive distribution (Normal-Inverse-Gamma, "evidential regression"), not a point.

It started as a port of an earlier TensorFlow project. The port was verified number for number against a frozen
TensorFlow reference. It then grew into a research platform with:

- a modular model (expert routing, a Bayesian layer, towers that each train on their own loss);
- walk-forward evaluation, with costs, in a capital account;
- a backtest package that has no dependency on the model.

> **What this project is not.** It does not claim to make money. The best candidate was tested once on a sealed,
> never-seen period, and it **failed** there (see the results below). A paper-trading bot exists, but nothing trades
> real money. The rest of this page shows the engineering that keeps every number honest, including the numbers that
> came out negative.

---

## Highlights

| | |
|---|---|
| **Verified port** | The PyTorch model reproduces the frozen TensorFlow reference within float tolerance: layer outputs, sub-layer internals (attention scores, SwiGLU, NIG parameters), losses and gradients. The reference files are in `reference/` and an independent audit of them is in `ORACLE_REVIEW.md`. |
| **Uncertainty-aware model** | Normal-Inverse-Gamma heads (`src/nig_timenet_torch/model/nig_layers.py`) give a mean, aleatoric noise and epistemic doubt for every target. Separate confidence heads, a Bayes-by-Backprop layer (`src/nig_timenet_torch/model/modular/bayes.py`) and seed ensembles are compared against each other. |
| **Modular architecture** | stem → trunk → routed experts (shared + top-k, a regime router) → per-target towers → heads. The model is assembled from a strict settings tree and registries (`src/nig_timenet_torch/model/modular/`). Gradient routing lets each loss train only its own layers. |
| **Leakage-safe data** | Features at time *t* use only bars closed at *t*. Splits are purged by the label's end time and embargoed (`src/nig_timenet_torch/data_io/split_plan.py`). Sealed coins and a time seal are enforced by the data loader, not by convention. |
| **Honest evaluation** | Every metric has its trivial baseline next to it, and a test proves that the baseline scores what it should (`src/nig_timenet_torch/stats/metrics.py`). Confidence intervals come from a day-block bootstrap and are corrected for multiple testing. Profit is measured after fees in a compounding capital account, next to buy-and-hold and a random-timing placebo (`src/nig_timenet_torch/eval/account.py`). |
| **Pre-registration** | The question, the metric and the accept rule are written before a number is read (for example `docs/audit/2026-12-06-mx-real-4h/PREREGISTERED.md`). Every arm that fails gets a written "failure reading" before the next one starts. |
| **Independent backtester** | `src/nig_backtest/` reads only the model's outputs and candles. It has no import of the model package, and tests check that both ways. Strategies are data (JSON rules) and run from the command line (`nig-backtest`). |
| **Reproducible GPU runs** | Jobs are JSON files queued on a git branch. A Colab runner checks out the pinned commit, asserts the device, runs the job under a wall-clock guard and publishes the results back to git (`src/nig_timenet_torch/colab/`). |
| **Paper-trading bot** | `src/nig_timenet_torch/trade/` runs the frozen model once per closed 4 h bar on Binance futures data. It plans and fills orders, has a kill switch, and journals every step. Its live data chain reproduces the training-time predictions exactly. It runs in paper or testnet mode; live mode needs an explicit flag and an environment variable (`docs/trading/RUNBOOK.md`). |
| **Engineering discipline** | 1,800+ tests, 2,300+ cases with their parameters (the fast suite must stay under 5 minutes on CPU). Ruff lint. Ratchets in CI that stop bad patterns from growing. Pinned defaults: changing one needs a written decision record. Every module carries a card, and the code map (`docs/MAP.md`) is generated from those cards. |

---

## Architecture

```mermaid
flowchart TB
    subgraph data["Data (src/nig_timenet_torch/data, data_io)"]
        direction LR
        A[Exchange candles] --> B[Feature pipeline<br/>indicators, market & BTC-relative channels]
        B --> C[Contract artifact<br/>manifest, sealed coins, time seal]
        C --> D[Purged + embargoed splits<br/>walk-forward folds]
    end
    subgraph model["Model (src/nig_timenet_torch/model)"]
        direction LR
        E[Stem] --> F[Trunk<br/>transformer / GRU / TCN / iTransformer]
        F --> G[Routed experts<br/>shared + top-k, regime router]
        G --> H[Towers per target]
        H --> I[NIG heads: mu, nu, alpha, beta<br/>+ confidence, class, decision]
    end
    subgraph eval["Evaluation (src/nig_timenet_torch/eval, stats)"]
        direction LR
        J[Prediction table] --> K[Battery: skill, calibration,<br/>trivial baselines, block-bootstrap CI]
        J --> L[Capital account: fees, CAGR,<br/>Sharpe, drawdown vs placebo]
    end
    D --> E
    I --> J
    J --> M[nig_backtest<br/>independent, rules as data]
```

The code is in layers, and the layers are enforced. `core` imports nothing from the package and `stats` imports only
`core`. `model` and `trainer` never import `workflow`. There is one trainer, one evaluation path and one prediction
table. Rule G7 in `docs/RULES.md` is checked by an AST scan in `tests/test_rules_growth.py`.

| Package | What it holds |
|---|---|
| `src/nig_timenet_torch/core` | Strict config (unknown keys raise), the generic registry, schemas, seeding, costs |
| `src/nig_timenet_torch/data` | The data pipeline: download, indicators, cross-coin channels, path labels |
| `src/nig_timenet_torch/data_io` | The artifact contract, purged splits, synthetic test environments with known answers |
| `src/nig_timenet_torch/model` | Encoders, NIG layers, and the modular model (`modular/`: experts, Bayes, towers, flow) |
| `src/nig_timenet_torch/trainer` | The trainer, task losses, Kendall uncertainty weighting, selection metrics, checkpoints |
| `src/nig_timenet_torch/eval` | The evaluation battery, capital account, error maps, calibration, trade selection |
| `src/nig_timenet_torch/stats` | Every metric, defined once, each with its trivial baseline |
| `src/nig_timenet_torch/workflow` | The run steps: single split, walk-forward, health report, panel report |
| `src/nig_timenet_torch/doctor` | Model doctor: readiness, gradient and influence diagnostics |
| `src/nig_timenet_torch/colab` | The reproducible GPU job runner (queue, device assert, publish) |
| `src/nig_timenet_torch/trade` | The paper-trading bot (paper / testnet; live only behind an explicit switch) |
| `src/nig_backtest` | The stand-alone backtester |
| `lab/` | A small, fast sandbox beside the main model for quick model and target trials |

---

## Quick start (CPU, no data download)

```bash
git clone https://github.com/yuosef772424/nig-timenet-torch.git && cd nig-timenet-torch
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
pip install -e ".[dev,data]"

# 1. The fast test suite (under 5 minutes on 4 CPU cores)
pytest -q

# 2. Train the model on a synthetic market whose true answer is known (about 2 minutes on CPU).
#    The run prints how close each head's mean comes to the true conditional mean: correlation, slope, calibration.
python -m nig_timenet_torch.workflow.e1_arms /tmp/nig-demo '{"baseline": {}}' 0 --epochs 3

# 3. The input contract of the stand-alone backtester
nig-backtest contract
```

The real data runs (Binance klines, the 4 h panel of many coins) run on a Colab GPU from the notebooks in `notebooks/`
(see `notebooks/README.md`).

---

## What the experiments found so far

Each result links to its results note. The note also holds the rule that was written before the number was read,
and the reading of why it failed.

1. **The port is exact.** The TensorFlow oracle and the PyTorch model agree on outputs, losses and gradients.
   This gave every later experiment a trusted starting point.
2. **Skill is not profit.** On the 4 h panel, relative inputs plus a cross-sectional rank loss raised the close head's
   rank IC from 0.06 to 0.11, well beyond the seed spread. That gain did not reach the profit after fees, because the
   gross edge of a 4 h book was under half its trading cost (`docs/results/panel-001.md`).
3. **Longer horizons get past the cost wall, but only just.** A daily model with a two-day label passed its
   pre-registered accept rule on both seeds: about +1 % to +4.5 % a year at about 10 % exposure, where always-long
   lost 16.9 % a year. The confidence interval still contains zero, and the note says so (`docs/results/dy1-daily-001.md`).
4. **The modular model looked good in walk-forward.** Over 7 folds (2023 to 2026) at maker fees, one book stayed
   positive in 7 of 7 folds, with a block-bootstrap CI above zero and a return-to-drawdown (Calmar) of 1.95. It also
   held on fresh seeds (6 of 7 folds, CI above zero). Filters that only worked at taker fees were rejected on fresh
   seeds as selection effects (`docs/results/mx-real-4h-016.md`, `docs/results/mx-real-4h-017.md`).
5. **It failed out of sample.** Two pre-registered tests on data the model had never seen gave the final verdict:
   - On the one unread period (June to September 2026), the book lost money on both 8-seed ensembles
     (`docs/results/live-001.md`).
   - On the sealed period (October to December 2026), the frozen production ensemble lost 0.35 % a day, with the
     whole 90 % CI below zero (`docs/results/seal-001.md`).

   A probability-of-backtest-overfitting check (PBO 0.28, `docs/results/pbo-001.md`) showed that the arm choice was
   not the main cause. The edge that every arm shared in 2023 to 2026 went away, and the long leg bought the coins
   that had just risen most, which then reversed.

6. **A blind audit then found out why the model was weak.** An auditor who saw only the code, the job file and candles named
   four design faults. The largest: no loss about direction reached most of the network, so a planted signal 12 bars
   back was recovered at 0.05 where a ridge reached 0.41 (`docs/audit/2026-12-22-blind-audit/REPORT.md`). A run that
   still uses one of these designs now prints the evidence against it
   (`src/nig_timenet_torch/workflow/design_warnings.py`).
7. **The repaired model ranks coins on new data, and still does not pay.** On about 197 coins a day its rank IC is 0.066
   to 0.076 on three seeds, above a ridge on the same inputs (0.052), and its return after costs and funding is about
   zero or below (`docs/results/directw-001.md`). A published cross-section model is being tested next. No claim is made
   about it before its registered reading.

Points 4 to 7 are the kind of result this project is built to produce. A strategy looked good in walk-forward. Its test
on unseen data was fixed in writing before the data was read. When it failed, the failure was recorded, its causes were
found and repaired, and the repair was tested as strictly.

Smaller experiments in `lab/` (fast models, including a DeepSeek-style token language model tried with reinforcement
learning) have not found a candidate that pays after costs either. Each one is recorded with its pre-registration.

---

## How the project is run

The project is run like a small research team with written, machine-checked rules:

- **`docs/RULES.md`.** Each rule states the past incident that caused it and how it is enforced (a test, a CI step or a
  script). Examples:
  - *"every metric states what a trivial model scores on it"*;
  - *"a GPU job on CPU fails"*;
  - *"a changed default needs a decision record"*.
- **`docs/PHILOSOPHY.md`** and **`docs/MODEL_DEV_PROTOCOL.md`.** These set the research loop:
  - pre-register;
  - check on a known answer;
  - take a small real look;
  - run a GPU smoke test;
  - compare arms × seeds;
  - walk forward;
  - read against the baselines;
  - record the result.

  Gradient, confidence and uncertainty gates must pass on synthetic data before any full training.
- **`docs/decisions/`.** Every change to a default has its decision record. **`docs/results/`** holds one note per
  experiment. **`docs/bottlenecks.csv`** is the register of what limits the project now; solved rows
  move to `docs/registers_closed.csv` with the reason.
- **AI-assisted development.** The owner sets the direction and makes the research decisions. Most of the
  implementation is written by AI coding agents (Claude Code) working under these rules. The rules, ratchets and
  generated docs exist partly so that many short agent sessions still add up to one coherent, verified codebase. The
  commit history shows this openly.

To find code, `python -m tools.find <words>` names the best modules, `--users <file>` lists what imports one, and
`--tests` prints the test command for your change. Where to read next: `docs/MAP.md` (where each module is), `docs/ROADMAP.md` (the plan, "Now" at the top),
`docs/STATUS.md` (the current state) and `docs/BACKTEST.md` (the backtester).
