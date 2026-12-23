# D-061 — RelativeGQAttention as an option of the modular transformer trunk (owner task 2026-12-20)

Date: 2026-12-20
Owner decision: owner message 2026-12-20 ("RelativeGQAttention, I want you to add it to our model"); the option is new and OFF by default, so today's model is unchanged; making it the default is left to the owner after a paired arm (IDEAS RELPOS). No record explains why the modular trunk left the hand-written block for `nn.TransformerEncoderLayer` (D-055 says "a clean build, no compatibility obligation to v2"), and no result compares the two.
Why: the old block (`model/layers.py` TransformerBlock) carried a learned relative-position bias and optional grouped K / V heads; the modular trunk has absolute positions from the stem only. With one token per bar (patch_len 1) the distance between tokens is the distance between bars.

## What changes behaviour
- `TrunkSettings(attention)` (new, default `torch` = `nn.TransformerEncoderLayer`, as before): `relative_gqa` builds the trunk from `RelativeBlock` (pre-norm LayerNorm, `RelativeGQAttention`, GELU feed-forward of the same width, dropout as the torch layer); only the attention differs.
- `TrunkSettings(n_kv_heads)` (new, default `None` = n_heads, plain multi-head): K / V heads of `relative_gqa`; must divide `n_heads`.
- `TrunkSettings(max_rel_pos)` (new, default `16`): the relative distance is clipped to +-16 (read only by `relative_gqa`).
- `trunk.causal` works with `relative_gqa` (the mask lives in the attention). `gru` and `mlp` refuse `attention` / `n_kv_heads`.
- Test `tests/model/modular/test_relative_attention.py` (default state_dict identical to before, relative bias present, causal blindness, refused combinations).

## Not changed
No preset, job or default of any run. The relative block has no fused eval path (slower than the torch layer); it was not trained or timed here.

## Machine-checked defaults (rule B1)
- `nig_timenet_torch.model.modular.settings.ModularSettings(trunk)`: `TrunkSettings(kind='transformer', n_layers=2, n_heads=4, ffn_mult=2, dropout=0.1, readout='last_mean', causal=False)` -> `TrunkSettings(kind='transformer', n_layers=2, n_heads=4, ffn_mult=2, dropout=0.1, readout='last_mean', causal=False, attention='torch', n_kv_heads=None, max_rel_pos=16)`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(attention)`: `<new>` -> `'torch'`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(max_rel_pos)`: `<new>` -> `16`
- `nig_timenet_torch.model.modular.settings.TrunkSettings(n_kv_heads)`: `<new>` -> `None`
