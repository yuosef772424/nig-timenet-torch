"""Modular model settings tree

PURPOSE: Strict frozen settings of the modular model: one dataclass per section (stem, trunk, towers, heads); unknown
    keys raise, the tree round-trips through JSON, dotted-key updates.
TAGS: modular model, settings, frozen dataclass, dotted keys, towers, trunk gradient, round trip, strict
PITFALLS: kind names are checked when the stage is built (registries), not here; `trunk_grad` 0.0 means the tower's
    loss never reaches stem / trunk (defaults: uncertainty and confidence 0.0); changing a default is a decision
    (docs/decisions), pinned by tests/pins/defaults.json.

Same shape as `data.settings.DataSettings`: ``ModularSettings.updated({"towers.mean.width": 64})``, ``to_dict`` /
``from_dict`` through `core.config`. Every field is read by the stage that builds from it (rule G4).
"""

from dataclasses import dataclass, field
from typing import Any

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.scalers import FITTED_SCALE, INPUT_SCALERS

__all__ = ["StemSettings", "TrunkSettings", "TowerSettings", "TowersSettings", "HeadSettings",
           "TrunkObjectiveSettings", "ModularSettings",
           "TOWER_NAMES"]

TOWER_NAMES = ("mean", "uncertainty", "confidence", "classification")


def _tuple(value: Any) -> Any:
    """Lists (from JSON / notebooks) become tuples so a frozen settings tree stays hashable."""
    return tuple(_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value


def _positive(what: str, **values: float) -> None:
    bad = {k: v for k, v in values.items() if not v > 0}
    if bad:
        raise ValueError(f"{what}: must be > 0, got {bad}")


@dataclass(frozen=True)
class StemSettings:
    """Raw window (B, T, F) -> tokens (B, P, d_model)."""
    kind: str = "patch_linear"        # a name of registry.STEMS
    d_model: int = 32
    patch_len: int = 4                # patch_linear only
    patch_stride: int = 2             # patch_linear only
    input_scaler: str = "train_std"   # a name of scalers.INPUT_SCALERS ("none" = the raw window as it is)
    dropout: float = 0.1

    def __post_init__(self):
        INPUT_SCALERS.entry(self.input_scaler)   # an unknown name raises with the known names
        _positive("StemSettings", d_model=self.d_model, patch_len=self.patch_len, patch_stride=self.patch_stride)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"StemSettings.dropout must be in [0, 1), got {self.dropout}")


@dataclass(frozen=True)
class TrunkSettings:
    """Tokens (B, P, d_model) -> h (B, d_model)."""
    kind: str = "transformer"         # a name of registry.TRUNKS
    n_layers: int = 2
    n_heads: int = 4                  # transformer only
    ffn_mult: int = 2                 # transformer only: feed-forward width = ffn_mult * d_model
    dropout: float = 0.1

    def __post_init__(self):
        _positive("TrunkSettings", n_layers=self.n_layers, n_heads=self.n_heads, ffn_mult=self.ffn_mult)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"TrunkSettings.dropout must be in [0, 1), got {self.dropout}")


@dataclass(frozen=True)
class TowerSettings:
    """One tower: the layers between the Flow entries it reads and its head group."""
    kind: str = "mlp"                 # a name of registry.TOWERS
    depth: int = 1
    width: int = 32
    dropout: float = 0.1
    reads: tuple[str, ...] = ("h",)   # Flow entries, concatenated on the last dim in this order
    trunk_grad: float = 1.0           # grad_scale on every input read: 1 = full gradient, 0 = none reaches the trunk

    def __post_init__(self):
        object.__setattr__(self, "reads", _tuple(self.reads))
        _positive("TowerSettings", width=self.width)
        if self.depth < 0 or not self.reads or not 0.0 <= self.dropout < 1.0 or self.trunk_grad < 0.0:
            raise ValueError("TowerSettings: depth >= 0, a non-empty reads, dropout in [0, 1) and trunk_grad >= 0 "
                             f"are required (got {self})")


def _own_loss_tower() -> TowerSettings:
    return TowerSettings(trunk_grad=0.0)


@dataclass(frozen=True)
class TowersSettings:
    """The four towers. Uncertainty and confidence learn in their own layers without pushing the trunk."""
    mean: TowerSettings = field(default_factory=TowerSettings)
    uncertainty: TowerSettings = field(default_factory=_own_loss_tower)
    confidence: TowerSettings = field(default_factory=_own_loss_tower)
    classification: TowerSettings = field(default_factory=TowerSettings)


@dataclass(frozen=True)
class HeadSettings:
    """What the heads emit and the NIG parametrisation."""
    targets: tuple[str, ...] = tuple(TARGET_COLUMNS)
    classification: bool = True       # a binary classification head per target
    ordered_means: bool = True        # mu_high = mu_close + softplus, mu_low = mu_close - softplus (all 3 targets only)
    nu_min: float = 0.1
    alpha_min: float = 2.0
    beta_min: float = 0.01
    label_scale: str | None = FITTED_SCALE   # "train_std": s fitted on the train labels (scalers.fit_scalers); or None
    unc_max: float = 20.0

    def __post_init__(self):
        object.__setattr__(self, "targets", _tuple(self.targets))
        bad = [t for t in self.targets if t not in TARGET_COLUMNS]
        if bad or not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError(f"HeadSettings.targets: distinct names among {TARGET_COLUMNS}, got {self.targets}")
        if self.label_scale is not None and self.label_scale != FITTED_SCALE:
            raise ValueError(f"HeadSettings.label_scale: None or {FITTED_SCALE!r}, got {self.label_scale!r}")
        _positive("HeadSettings", nu_min=self.nu_min, alpha_min=self.alpha_min, beta_min=self.beta_min,
                  unc_max=self.unc_max)
        if self.alpha_min <= 1.0:
            raise ValueError(f"HeadSettings.alpha_min must be > 1 (the NIG variance needs alpha - 1 > 0), "
                             f"got {self.alpha_min}")


@dataclass(frozen=True)
class TrunkObjectiveSettings:
    """The trunk's own loss (owner O-9): ``kind`` "none" adds nothing; "difficulty" adds a head on h that predicts
    log(|label - ridge| + eps), ``ridge`` = a closed-form ridge of the ``target`` label on the scaled input window,
    fitted on TRAIN rows by scalers.fit_scalers."""
    kind: str = "none"                # a name of registry.TRUNK_OBJECTIVES
    target: str = "close"             # the price target whose regression label is the ridge's and the loss's
    width: int = 32                   # hidden width of the difficulty head
    ridge_l2: float = 1.0             # ridge penalty on the standardised window (the intercept is free)
    eps: float = 1e-4                 # inside the log of the difficulty target (label units)

    def __post_init__(self):
        _positive("TrunkObjectiveSettings", width=self.width, ridge_l2=self.ridge_l2, eps=self.eps)
        if self.target not in TARGET_COLUMNS:
            raise ValueError(f"TrunkObjectiveSettings.target: one of {TARGET_COLUMNS}, got {self.target!r}")


@dataclass(frozen=True)
class ModularSettings:
    """The whole modular model."""
    stem: StemSettings = field(default_factory=StemSettings)
    trunk: TrunkSettings = field(default_factory=TrunkSettings)
    towers: TowersSettings = field(default_factory=TowersSettings)
    heads: HeadSettings = field(default_factory=HeadSettings)
    trunk_objective: TrunkObjectiveSettings = field(default_factory=TrunkObjectiveSettings)

    @classmethod
    def from_dict(cls, d: dict, *, strict: bool = True) -> "ModularSettings":
        return cfg.from_dict(cls, d, strict=strict)

    def to_dict(self) -> dict:
        return cfg.to_dict(self)

    def updated(self, patch: dict | None = None, /, **changes) -> "ModularSettings":
        """A copy with `patch` applied: ``s.updated({"towers.mean.width": 64, "trunk.kind": "gru"})``."""
        return cfg.updated(self, patch, **changes)
