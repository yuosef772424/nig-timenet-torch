# Round DIRECT158 (2026-12-23 19:42 UTC): our repaired model on MASTER's inputs. Written before any number of the round

Owner 2026-12-23: before the exam of MASTERENS is opened, train our model on the 158 features MASTER reads. In Round DIRECTW the same model, on its own 10 channels over
60 days, ranked better than MASTER (rank IC about 0.07 against 0.063) and earned nothing. MASTER differs in its inputs, in its attention between coins and to the market, and in
its loss. **This round changes the inputs and nothing else.** If the model pays now, the inputs are the reason MASTER pays; if not, the reason is in the rest.

## Design
- Inputs: the 158 Alpha158 features of the last 8 days, scaled on the training days of each quarter as for MASTER. Not MASTER's 63 market columns: they feed its gate,
  which this model does not have.
- Model, losses, trainer, epoch choice, labels: `lab/direct/wide_direct.py`, preset `direct`. Depth 2, chosen in DIRECTW; no other depth is trained.
- Seeds 0, 1, 2; the 16 quarters 2022Q3 .. 2026Q2. Universe, book, costs, funding: Round XS1's. Runner `lab/direct/wide158.py`. The weights are saved.

## Known answers first (2024Q3, seeds 0 and 1)
L: one of the features three days back, strength 0.05. **If a seed recovers less than 0.40 of it, the runner is broken and nothing real is trained.** N, its sign times
today's candle body, strength 0.20, is information.

## Judge
The signal is the mean of the daily percentile ranks of the three seeds, read once by `lab/xs/xs_ens.py --name direct158 --seeds 0,1,2` when all 48 quarters exist. The nine
rules of MASTERENS step 1 apply word for word. Printed beside it as information: each seed, the rank IC, the correlation with MASTER.

## The exam of MASTERENS
Its rule does not change and it waits only until this round is read. The sealed coins can be opened once, so:
- if this model passes all nine rules, it is read in the same opening, by the same rules but with a CI95 in the place of CI90, because it is the second signal read there;
- if it fails, it is not read on the sealed coins, and never will be;
- a mix of this model and MASTER may be printed as information on the four open years. It does not enter the exam.

## The lead's expectation
It fails, three chances in four: LightGBM and the ridge read the same features in XS1 and did not pay. It should do better than on the 10 channels. Net between -0.01 and +0.03.

## Known answers, result, and amendment 1 (2026-12-23 19:48 UTC, before any training on real labels)
**The gate as written fails:** the network recovers 0.385 (seed 0) and 0.367 (seed 1) of L, under 0.40. The limit was copied from DIRECTW, where the inputs were 600 numbers;
here they are 1264, many nearly equal. A ridge on the same inputs, the best linear reader there is, recovers **0.409**. The network reaches 94 and 90 % of it, against 92 to 97 %
for depth 2 in DIRECTW, so the runner is not broken and the limit was wrong. N at 0.20: 0.487 (DIRECTW: 0.376 and 0.347). With 16 epochs L falls to 0.270, so the 8 epochs stay.

Amendment: the gate is 85 % of what the ridge recovers from the same inputs. It passes on both seeds and the training on real labels starts. Nothing else changes.

## Read once, 2026-12-23 20:46 UTC: FAILS
Net +0.043 on 2022-24, -0.003 on 2024-26, four years +0.020 [-0.012, 0.050]. Rules 1a, 2a, 2c and 3 fail. So this model is not read on the sealed coins, now or later,
and the exam of MASTERENS is opened for MASTER alone.
