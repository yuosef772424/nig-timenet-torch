"""Modular model registries

PURPOSE: The registries of the modular model (STEMS, TRUNKS, TOWERS, TRUNK_OBJECTIVES): a component is one
    factory function plus one register line, like a custom-feature family.
TAGS: registry, stems, trunks, towers, trunk objectives, modular model, factory, one component one function
PITFALLS: factory signatures differ per registry (see each); unknown names raise with the known names; a module that
    registers at import time must not be re-executed.
"""

from nig_timenet_torch.core.registry import Contract, Registry

__all__ = ["STEMS", "TRUNKS", "TOWERS", "TRUNK_OBJECTIVES", "REGIME_INPUTS", "ROUTERS", "EXPERTS"]

#: fn(settings.StemSettings, n_features, seq_len) -> (module: x (B, T, F) -> tokens (B, P, d), d); the module has
#: an ``n_tokens`` attribute
STEMS = Registry("stem", Contract("stem", required_meta=("doc",)))
#: fn(settings.TrunkSettings, d_model, n_tokens) -> (module: tokens (B, P, d) -> h (B, d_out), d_out)
TRUNKS = Registry("trunk", Contract("trunk", required_meta=("doc",)))
#: fn(settings.TowerSettings, in_width, settings.BayesSettings) -> (module: (B, in_width) -> (B, out_width), out_width)
TOWERS = Registry("tower", Contract("tower", required_meta=("doc",)))
#: fn(settings.TrunkObjectiveSettings, seq_len, n_features, d_h, input_scaler) -> module (x (B, T, F), h (B, d_h) ->
#: output dict) or None (no stage); ``head_kind``: the HEAD_REGISTRY kind of its outputs (None = no head)
TRUNK_OBJECTIVES = Registry("trunk_objective", Contract("trunk_objective", required_meta=("doc", "head_kind")))
#: fn(settings.RegimeSettings, n_features, scaler) -> (module: x (B, T, F) -> regime (B, width), width)
REGIME_INPUTS = Registry("regime_input", Contract("regime_input", required_meta=("doc", "reads")))
#: fn(settings.RouterSettings, n_routed, in_width, regime_module) -> module reading ``meta["reads"]`` (+ h when
#: read_h) and returning {"gates", "router_logits"}; ``reads`` must lie in the allowlist ``experts.ROUTER_READS``
ROUTERS = Registry("router", Contract("router", required_meta=("doc", "reads")))
#: fn(settings.ExpertsSettings, h_width) -> module (h, gates) -> h.moe
EXPERTS = Registry("expert", Contract("expert", required_meta=("doc",)))
