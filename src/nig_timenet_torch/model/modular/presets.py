"""Modular model presets

PURPOSE: Named patches (dotted keys) for ModularSettings.updated, composed in order like data/presets.py:
    small (the defaults), coupled (every tower sends gradient into the trunk), gru, difficulty (trunk objective),
    tiny (tests).
TAGS: presets, modular model, settings, dotted keys, coupled, tiny
PITFALLS: a preset is a patch, not a full config: unknown keys raise when applied; later presets win over earlier
    ones on the same key.
"""

from nig_timenet_torch.model.modular.settings import TOWER_NAMES, ModularSettings

__all__ = ["PRESETS", "preset"]

PRESETS = {
    "small": {},
    "coupled": {f"towers.{n}.trunk_grad": 1.0 for n in TOWER_NAMES},
    "gru": {"trunk.kind": "gru"},
    "difficulty": {"trunk_objective.kind": "difficulty"},
    "tiny": {"stem.d_model": 8, "towers.mean.width": 8, "towers.uncertainty.width": 8,
             "towers.confidence.width": 8, "towers.classification.width": 8, "trunk.n_layers": 1},
}


def preset(*names: str, base: ModularSettings | None = None) -> ModularSettings:
    """`base` (default: ModularSettings()) with the named presets applied in order."""
    settings = base or ModularSettings()
    for n in names:
        if n not in PRESETS:
            raise KeyError(f"unknown preset {n!r}; known: {sorted(PRESETS)}")
        settings = settings.updated(PRESETS[n])
    return settings
