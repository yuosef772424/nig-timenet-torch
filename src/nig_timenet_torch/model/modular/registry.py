"""Modular model registries

PURPOSE: The three registries of the modular model (STEMS, TRUNKS, TOWERS): a component is one factory function
    plus one register line, like a custom-feature family.
TAGS: registry, stems, trunks, towers, modular model, factory, one component one function
PITFALLS: factory signatures differ per registry (see each); unknown names raise with the known names; a module that
    registers at import time must not be re-executed.
"""

from nig_timenet_torch.core.registry import Contract, Registry

__all__ = ["STEMS", "TRUNKS", "TOWERS"]

#: fn(settings.StemSettings, n_features, seq_len) -> (module: x (B, T, F) -> tokens (B, P, d), d); the module has
#: an ``n_tokens`` attribute
STEMS = Registry("stem", Contract("stem", required_meta=("doc",)))
#: fn(settings.TrunkSettings, d_model, n_tokens) -> (module: tokens (B, P, d) -> h (B, d_out), d_out)
TRUNKS = Registry("trunk", Contract("trunk", required_meta=("doc",)))
#: fn(settings.TowerSettings, in_width) -> (module: (B, in_width) -> (B, out_width), out_width)
TOWERS = Registry("tower", Contract("tower", required_meta=("doc",)))
