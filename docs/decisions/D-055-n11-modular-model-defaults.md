# D-055 — n11 modular model defaults

Date: 2026-12-06
Owner decision: owner task 2026-12-06 ("several experts the model chooses from; each expert can take one pattern"; then "start the work with Sonnet agents"), plan `docs/plans/2026-12-06-modular-model.md` step MX5 (E5) and MX1 (the `modular` architecture).
Why: every line is a NEW default of a new, opt-in component; no existing default changes and no existing run changes behaviour. E5 is the known-answer environment the experts are tested on before any real data (`docs/PHILOSOPHY.md` section 2, step 2).

## What changes behaviour
- `RegimeSyntheticSettings`: the E4 defaults (inherited, unchanged) plus two regimes on a persistent per-bar Markov chain (`stay_prob` 0.98, mean run about 25 blocks), the market factor's sd x1.0 / x2.5 per regime so the regime is readable from the input window, and the planted f1 coefficient +1 / -1 per regime so the pooled IC is about 0 while each regime holds the full planted IC. `vol_sd` is 0.2 instead of E4's 0.35: measured by the builder, 0.35 blurs the regimes (threshold accuracy 0.735-0.811 against 0.855 at 0.2). Numbers on the default settings, seed 1: pooled ridge rank IC 0.010, ridge with the true regime interaction 0.117, oracle 0.121.
- `build_regime_synthetic` / `write_regime_synthetic`: settings None = the defaults above; `write` refuses to overwrite and records the git HEAD, as E4's writer does.
- `model.modular` (architecture `modular`, opt-in; the default architecture stays `nig_timenet_v2`): a clean build with no compatibility obligation to v2 (owner 2026-12-06). Stem `patch_linear` d_model 32 (patches of 4 bars, stride 2, inputs standardised on TRAIN), trunk = 2 pre-norm transformer blocks with a last+mean readout, one `mlp` tower of width 32 per head group. The routing defaults ARE the owner's design: `mean` and `classification` towers send their gradient into the trunk (`trunk_grad` 1.0), `uncertainty` and `confidence` do not (0.0), so those losses train only their own layers (test `tests/model/modular/test_model.py::test_gradient_routing_table`); preset `coupled` sets every tower to 1.0 (the comparison arm). Heads keep the NIG floors of today's model (nu 0.1, alpha 2.0, beta 0.01) in units of a label scale fitted on TRAIN, so the beta floor no longer sits in raw-label units (B-052). d_model 32 rather than 16: a starting size for the MX arms, not a measured choice; the scaling curve of the deferred speed-up work decides it.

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
- `nig_timenet_torch.model.modular.assembly.Stage(trunk_grad)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.assembly.build_modular(head_types)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.assembly.build_modular(overrides)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.assembly.build_modular(preset)`: `<new>` -> `()`
- `nig_timenet_torch.model.modular.assembly.build_modular(price_targets)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.presets.preset(base)`: `<new>` -> `None`
- `nig_timenet_torch.model.modular.settings.HeadSettings(alpha_min)`: `<new>` -> `2.0`
- `nig_timenet_torch.model.modular.settings.HeadSettings(beta_min)`: `<new>` -> `0.01`
- `nig_timenet_torch.model.modular.settings.HeadSettings(classification)`: `<new>` -> `True`
- `nig_timenet_torch.model.modular.settings.HeadSettings(label_scale)`: `<new>` -> `'train_std'`
- `nig_timenet_torch.model.modular.settings.HeadSettings(nu_min)`: `<new>` -> `0.1`
- `nig_timenet_torch.model.modular.settings.HeadSettings(ordered_means)`: `<new>` -> `True`
- `nig_timenet_torch.model.modular.settings.HeadSettings(targets)`: `<new>` -> `('high', 'low', 'close')`
- `nig_timenet_torch.model.modular.settings.HeadSettings(unc_max)`: `<new>` -> `20.0`
- `nig_timenet_torch.model.modular.settings.ModularSettings(heads)`: `<new>` -> `HeadSettings(targets=('high', 'low', 'close'), classification=True, ordered_means=True, nu_min=0.1, alpha_min=2.0, beta_min=0.01, label_scale='train_std', unc_max=20.0)`
- `nig_timenet_torch.model.modular.settings.ModularSettings(stem)`: `<new>` -> `StemSettings(kind='patch_linear', d_model=32, patch_len=4, patch_stride=2, input_scaler='train_std', dropout=0.1)`
- `nig_timenet_torch.model.modular.settings.ModularSettings(towers)`: `<new>` -> `TowersSettings(mean=TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=1.0), uncertainty=TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=0.0), confidence=TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=0.0), classification=TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=1.0))`
- `nig_timenet_torch.model.modular.settings.ModularSettings(trunk)`: `<new>` -> `TrunkSettings(kind='transformer', n_layers=2, n_heads=4, ffn_mult=2, dropout=0.1)`
- `nig_timenet_torch.model.modular.settings.StemSettings(d_model)`: `<new>` -> `32`
- `nig_timenet_torch.model.modular.settings.StemSettings(dropout)`: `<new>` -> `0.1`
- `nig_timenet_torch.model.modular.settings.StemSettings(input_scaler)`: `<new>` -> `'train_std'`
- `nig_timenet_torch.model.modular.settings.StemSettings(kind)`: `<new>` -> `'patch_linear'`
- `nig_timenet_torch.model.modular.settings.StemSettings(patch_len)`: `<new>` -> `4`
- `nig_timenet_torch.model.modular.settings.StemSettings(patch_stride)`: `<new>` -> `2`
- `nig_timenet_torch.model.modular.settings.TowerSettings(depth)`: `<new>` -> `1`
- `nig_timenet_torch.model.modular.settings.TowerSettings(dropout)`: `<new>` -> `0.1`
- `nig_timenet_torch.model.modular.settings.TowerSettings(kind)`: `<new>` -> `'mlp'`
- `nig_timenet_torch.model.modular.settings.TowerSettings(reads)`: `<new>` -> `('h')`
- `nig_timenet_torch.model.modular.settings.TowerSettings(trunk_grad)`: `<new>` -> `1.0`
- `nig_timenet_torch.model.modular.settings.TowerSettings(width)`: `<new>` -> `32`
- `nig_timenet_torch.model.modular.settings.TowersSettings(classification)`: `<new>` -> `TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=1.0)`
- `nig_timenet_torch.model.modular.settings.TowersSettings(confidence)`: `<new>` -> `TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=0.0)`
- `nig_timenet_torch.model.modular.settings.TowersSettings(mean)`: `<new>` -> `TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=1.0)`
- `nig_timenet_torch.model.modular.settings.TowersSettings(uncertainty)`: `<new>` -> `TowerSettings(kind='mlp', depth=1, width=32, dropout=0.1, reads=('h',), trunk_grad=0.0)`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(dropout)`: `<new>` -> `0.1`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(ffn_mult)`: `<new>` -> `2`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(kind)`: `<new>` -> `'transformer'`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(n_heads)`: `<new>` -> `4`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(n_layers)`: `<new>` -> `2`
