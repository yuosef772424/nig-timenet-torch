# D-056 — n11 modular model defaults

Date: 2026-12-06
Owner decision: owner task 2026-12-06 ("several experts the model chooses from; each expert can take one pattern"; then "start the work with Sonnet agents"), plan `docs/plans/2026-12-06-modular-model.md` step MX5 (E5) and MX1 (the `modular` architecture).
Why: every line is a NEW default of a new, opt-in component; no existing default changes and no existing run changes behaviour. E5 is the known-answer environment the experts are tested on before any real data (`docs/PHILOSOPHY.md` section 2, step 2).

## What changes behaviour
- `RegimeSyntheticSettings`: the E4 defaults (inherited, unchanged) plus two regimes on a persistent per-bar Markov chain (`stay_prob` 0.98, mean run about 25 blocks), the market factor's sd x1.0 / x2.5 per regime so the regime is readable from the input window, and the planted f1 coefficient +1 / -1 per regime so the pooled IC is about 0 while each regime holds the full planted IC. `vol_sd` is 0.2 instead of E4's 0.35: measured by the builder, 0.35 blurs the regimes (threshold accuracy 0.735-0.811 against 0.855 at 0.2). Numbers on the default settings, seed 1: pooled ridge rank IC 0.010, ridge with the true regime interaction 0.117, oracle 0.121.
- `build_regime_synthetic` / `write_regime_synthetic`: settings None = the defaults above; `write` refuses to overwrite and records the git HEAD, as E4's writer does.

- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(base_tf)`: `<new>` -> `'4h'`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(beta_dispersion)`: `<new>` -> `0.3`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(beta_mean)`: `<new>` -> `1.0`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(burn_in_bars)`: `<new>` -> `128`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(horizon)`: `<new>` -> `2`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(label_codec)`: `<new>` -> `'logret_close'`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(market_sigma)`: `<new>` -> `0.012`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(market_vol_by_regime)`: `<new>` -> `(1.0, 2.5)`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(n_bars)`: `<new>` -> `2400`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(n_coins)`: `<new>` -> `50`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(n_regimes)`: `<new>` -> `2`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(reg_target_scale)`: `<new>` -> `1.0`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(seed)`: `<new>` -> `0`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(signal_bars)`: `<new>` -> `3`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(signal_by_regime)`: `<new>` -> `((1.0, 0.0), (-1.0, 0.0))`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(specific_ic)`: `<new>` -> `0.15`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(specific_sigma_dispersion)`: `<new>` -> `0.25`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(specific_sigma_median)`: `<new>` -> `0.01`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(start)`: `<new>` -> `'2023-01-01T00:00:00+00:00'`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(stay_prob)`: `<new>` -> `0.98`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(substeps)`: `<new>` -> `48`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(vol_persistence)`: `<new>` -> `0.97`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(vol_sd)`: `<new>` -> `0.2`
- `nig_timenet_torch.data_io.synthetic_regime.RegimeSyntheticSettings(window)`: `<new>` -> `32`
- `nig_timenet_torch.data_io.synthetic_regime.build_regime_synthetic(settings)`: `<new>` -> `None`
- `nig_timenet_torch.data_io.synthetic_regime.write_regime_synthetic(overwrite)`: `<new>` -> `False`
- `nig_timenet_torch.data_io.synthetic_regime.write_regime_synthetic(settings)`: `<new>` -> `None`
- `nig_timenet_torch.data_io.synthetic_regime.write_regime_synthetic(source_commit)`: `<new>` -> `''`
