# D-063 — Hardening campaign 2026-12, phase 2: costly code, agent burdens, warnings on faulty designs

Date: 2026-12-23
Owner decision: owner task 2026-12-23 (HC12): unused code may leave when it can be restored; "delete the burdens of earlier updates, they can be recovered
from any earlier commit"
Why: nothing in `src/`, `tests/`, `lab/`, `notebooks/` or the live docs called the functions these options belong to; each one still cost a pin, a card line and a read

## What changes behaviour
- The three options leave with their functions; no run used them. `fetch_all` still downloads candles. To get one back: `docs/RESTORE.md`.

- `nig_timenet_torch.data.fetch.fetch_symbol(http)`: `None` -> `<removed>`
- `nig_timenet_torch.eval.chicks_plots.plot_confusion_matrix_heatmap(filename)`: `None` -> `<removed>`
- `nig_timenet_torch.eval.chicks_plots.plot_confusion_matrix_heatmap(save_dir)`: `'analysis_outputs'` -> `<removed>`
