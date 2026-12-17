# Flip the chart on the real 4 h artifact (owner 2026-12-17), written before any real number

Question: does the test-time mirror symmetrisation mu_sym = (mu(x) - mu(mirror x)) / 2, which removed the lean and
raised the IC on every E4 seed (`README.md`), do the same on real data, where up and down are not mirror images and the
mirror of the 18 engineered features is approximate (`flip_real.py`: DMP / DMN swapped; close, RSI, MFI, POS_50,
Supertrend stretch, breadth and orthogonal momentum reflected around their TRAIN median; the rest kept)?

Runs: small modular model (transformer d_model 32, stem relative, rank_ic term), one split (the probe's real settings:
top 100 coins, 100 000 rows, lr 3e-4, up to 8 epochs, patience 3, best epoch by val_rank_ic_reg), seeds 0-2, arms A
(absolute label) and R (relative label). TEST read: share up of mu against the label's, close rank IC against the
realised return, calibration slope, the top / bottom 20 % long-short gross, and the agreement corr(mu, -mu(mirror)).

Accept (per arm): the symmetrised mean has |up - label up| <= 0.10 on every seed AND its IC is at least the plain
mean's minus the plain IC's seed sd on every seed. "Better" if, in addition, its IC is above the plain one on at least
2 of 3 seeds. Better on A or R -> the mirror enters training as augmentation (IDEAS FLIPTRAIN) and the walk-forward.
A mirror agreement below 0.3 means the model reads the chart and its mirror as different things (the real asymmetry,
or a wrong mirror of a feature): then the per-feature mirror is checked before any conclusion.
