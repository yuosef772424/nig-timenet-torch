# Readers of the interim XS1 numbers

Kept as they ran, for the record of `docs/handoff/2026-12-22-xs1-gpu-runs.md`; not linted, not a tool. Paths are those of the session or of the Colab
runtime (`/content/nig_early`, the session's scratch folder); the pickled signals that `simple_check.py` and `fund_early.py` read are gone with the session,
and `lab/xs/xs_run.py` makes them again.

| script | question |
|---|---|
| `part_read2.py` | MASTER seeds 0 and 1 and Kronos on 2024-07 .. 2026-06 |
| `early_read.py` | MASTER on 2022-07 .. 2024-06 |
| `shuf_read.py` | MASTER on labels permuted within the day |
| `simple_check.py` | is MASTER one of 37 simple signals |
| `fund_early.py` | the funding signal in 2022-24 |
| `depth_why.py` | Round DIRECT: why an IC of 0.034 does not pay |
