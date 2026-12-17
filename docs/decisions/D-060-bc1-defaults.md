# D-060 — Direction lean at the start and mean collapse: causes and two no-penalty fixes (owner task 2026-12-17)

Date: 2026-12-17
Owner decision: owner message 2026-12-17 ("fix the model's direction bias at the start of training and the collapse toward the mean, without penalising it or forcing it to output distributions"); both options are new and OFF by default, so today's model is unchanged; making either the default is left to the owner after the walk-forward (IDEAS BCWF).
Why: `docs/results/balance-collapse-001.md`: the seed's random last mean layer sets the side of every row at step 0 (up 0.95 / 0.00 / 1.00 on E5, 0.18 / 0.00 on real data); on E4 the mean is shrunk in the volatile rows (slope 1.05-1.23) because of the head's unit, and `own_sd` brings it to 0.99-1.07.

## What changes behaviour
- `mean_init` (new, default `torch` = the module's own init, as before): `zero` starts the mean at 0 on every row.
- `mean_scale` (new, default `label` = mu = s x layer, as before): `own_sd` makes mu = layer x the row's own detached predictive sd.
- `ModularSettings(heads)`: the HeadSettings default gains the two fields above with their old-behaviour values (tests `test_default_mean_init_is_todays_model`, `test_default_mean_scale_is_todays_model`).

- `nig_timenet_torch.model.modular.settings.HeadSettings(mean_init)`: `<new>` -> `'torch'`
- `nig_timenet_torch.model.modular.settings.HeadSettings(mean_scale)`: `<new>` -> `'label'`
- `nig_timenet_torch.model.modular.settings.ModularSettings(heads)`: `HeadSettings(targets=('high', 'low', 'close'), classification=True, ordered_means=False, decision=False, nu_min=0.1, alpha_min=2.0, beta_min=0.01, label_scale='train_std', unc_max=20.0, mean_layer='linear')` -> `HeadSettings(targets=('high', 'low', 'close'), classification=True, ordered_means=False, decision=False, nu_min=0.1, alpha_min=2.0, beta_min=0.01, label_scale='train_std', unc_max=20.0, mean_layer='linear', mean_init='torch', mean_scale='label')`
