# Round LONGTRAIN (2026-12-24 01:10 UTC, before any training): is our model cut off too early?

In OWNMSE (`docs/results/ownmse-001.md`) the kept epoch is the first in 20 of 48 nets and the last allowed one (8) in 18. The choice compares the first epoch's own validation
IC with means over three epochs later on, so one lucky first epoch wins. MASTER trains 20 to 35 epochs and lets no validation day choose.

## The arm
OWNMSE with 24 epochs (cosine rate over the 24) and the last weights kept: no early stop, no choice by the validation days (`lab/direct/wide158.py --loss day_mse --epochs 24
--last`). Everything else as in OWNMSE. Seeds 0, 1, 2, 16 quarters. The IC of every epoch on the validation days is stored for the reading, not used.

## The rule, once, when all 48 quarters exist
Paired by day with OWNMSE, four years, 5-day blocks, CI95 (`lab/xs/xs_jump.py`, "CHILD less PARENT, net"); `xs_ens.py --name direct158mse` for the nine rules.
- **LONGER IS BETTER:** the CI95 of the paired net is above 0 and the nine rules pass.
- **NEW BASE:** the nine rules pass, the paired net is at or above 0 and the spread of the three single seeds is below that of OWNMSE (0.030). A choice, not a proof.
- **SHORT TRAINING IS NOT THE CAUSE:** the paired net is below 0, or the nine rules fail. OWNMSE stays, and the short leg is the next question.
- **UNDECIDED:** anything else.
No futility look: the three seeds run side by side and the round is expected to end within the hour. No claim that it earns: these years have been read many times.

## Expected
Longer is better 10 %, new base 40 %, not the cause 40 %, undecided 10 %. In a market this noisy a longer training may also learn the noise.

## Speed change while running (2026-12-24 01:18 UTC, nothing read)
The loss took a third of the training time, because it looped over the days of a batch and waited for the card at each. It now computes all days at once. Value and gradient agree
with the old form to the rounding of single precision (largest gradient difference 6e-9 of 7e-3); only which of two equal returns is cut can differ. The first quarter of the three
seeds was finished with the old form. Six trainings share the card through NVIDIA MPS.
