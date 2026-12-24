# CONF158 (2026-12-24 12:44 UTC, before any number): is our model's confidence a filter for its trades?

Asked by the owner. On the older models it was not: the confident half of the trades was right more often and earned less (`docs/results/cs-hl-001.md`, `cs-hl-002.md`). The model has
changed since (158 inputs, MASTER's loss on the mean, 24 epochs), so it is measured again. CPU, no training, `lab/direct/conf158.py`.

## The four measures of sureness (of LONGTRAIN, `docs/results/longtrain-001.md`)
`confidence` (its own head, high = sure), `epistemic` and `aleatoric` of the close (low = sure), each the mean of the daily percentile ranks of seeds 0 to 2, and `agreement`: the
standard deviation of the six seeds' daily percentile ranks of the score (low = sure). The forward pass must first give back the saved scores.

## The books, all with the same number of coins, costs and hedge
- BASE: the best and the worst 10 % by the score (seeds 0 to 2), as always.
- SURE: from the best and the worst 20 %, the surer half on each side. UNSURE: the other half. WIDE: all of the 20 %, the same as a random half without its noise.

## The rule, once, 2022-07 .. 2026-06, paired by day, 5-day blocks, four measures so CI 98.75 %
- **A FILTER:** for some measure SURE less BASE has its interval above 0 and is above 0 on 2022-24 and on 2024-26.
- **NOT A FILTER:** for every measure SURE less BASE is at or below 0 over the four years or on one of the two spans.
- **UNDECIDED:** anything else.
Information: SURE less UNSURE (does the measure know anything?), the hit rate and the average win over the average loss of the positions by tercile of sureness, the rank IC by tercile, and the
daily rank correlation of each measure with the size of the model's error and with the coin's volatility.

## Expected
Not a filter 70 %, undecided 22 %, a filter 8 %. If one works it is `agreement`: the mean of the net and its risk heads no longer speak the same unit since the loss changed.
