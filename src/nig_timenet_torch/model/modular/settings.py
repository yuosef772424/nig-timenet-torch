"""Modular model settings tree

PURPOSE: Strict frozen settings of the modular model: one dataclass per section (stem, trunk, towers, heads); unknown
    keys raise, the tree round-trips through JSON, dotted-key updates.
TAGS: modular model, settings, frozen dataclass, dotted keys, towers, split per target, decision, round trip
PITFALLS: kind names are checked when the stage is built (registries), not here; `trunk_grad` 0.0 means the tower's
    loss never reaches stem / trunk (defaults: uncertainty, confidence and decision 0.0); towers.split per_target with
    heads.ordered_means raises (ModularSettings); changing a default is a decision (docs/decisions), pinned by
    tests/pins/defaults.json.

Same shape as `data.settings.DataSettings`: ``ModularSettings.updated({"towers.mean.width": 64})``, ``to_dict`` /
``from_dict`` through `core.config`. Every field is read by the stage that builds from it (rule G4).
"""

from dataclasses import dataclass, field
from typing import Any

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.cross_coin import CROSS_INPUTS
from nig_timenet_torch.model.scalers import FITTED_SCALE, INPUT_SCALERS

__all__ = ["StemSettings", "TrunkSettings", "TowerSettings", "TowersSettings", "HeadSettings", "RegimeSettings",
           "RouterSettings", "ExpertsSettings", "WTASettings", "TrunkObjectiveSettings", "BayesSettings",
           "ModularSettings", "TOWER_NAMES", "MEAN_LAYERS", "MEAN_INITS", "MEAN_SCALES", "MEAN_CENTERS",
           "TRUNK_READOUTS", "TRUNK_ATTENTIONS", "TOWER_SPLITS",
           "OBJECTIVE_READS", "ENCODINGS", "INPUT_EXTRAS"]

MEAN_LAYERS = ("linear", "bayes")
#: how the mean head's last layer starts: "torch" (the module default, a random offset of the mean per seed) or
#: "zero" (weights and bias 0: every row's mean starts at exactly 0, no side favoured; probe 2026-12-17)
MEAN_INITS = ("torch", "zero")          # the first name is today's behaviour
#: the unit of the mean head's last layer: "label" (mu = s x fc(z), s the TRAIN label sd: today's model) or "own_sd"
#: (mu = fc(z) x the row's own predictive sd, detached: the layer reads a move per unit of the row's risk, so a
#: volatile row's mean is not shrunk toward the calm rows' scale; probe 2026-12-17)
MEAN_SCALES = ("label", "own_sd")       # the first name is today's behaviour
#: the reference of every NIG mean output: "none" (today's model) or "group_median" (mu minus its timestamp's median,
#: in training and inference: the output of a relative-target model has no market level, like its label; needs the
#: cross-section run's timestamp channel; balance-collapse-003: the level of an uncentred relative model drifts)
MEAN_CENTERS = ("none", "group_median")  # the first name is today's behaviour
TRUNK_READOUTS = ("last_mean", "last")    # the first name is today's behaviour
#: the transformer trunk's attention: "torch" (nn.TransformerEncoderLayer's MultiheadAttention, today's trunk) or
#: "relative_gqa" (model.layers.RelativeGQAttention: no bias on q / k / v / o, optional grouped K / V heads and a
#: learned relative-position bias; the owner's request 2026-12-20)
TRUNK_ATTENTIONS = ("torch", "relative_gqa")   # the first name is today's behaviour
TOWER_NAMES = ("mean", "uncertainty", "confidence", "classification")
TOWER_SPLITS = ("shared", "per_target")
OBJECTIVE_READS = ("h", "h.moe")


def _tuple(value: Any) -> Any:
    """Lists (from JSON / notebooks) become tuples so a frozen settings tree stays hashable."""
    return tuple(_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value


def _positive(what: str, **values: float) -> None:
    bad = {k: v for k, v in values.items() if not v > 0}
    if bad:
        raise ValueError(f"{what}: must be > 0, got {bad}")


ENCODINGS = ("none", "ple", "slot")
# StemSettings.input_extra: per-window copies of the raw window, set beside the scaled input
INPUT_EXTRAS = ("window_std", "window_rms")


@dataclass(frozen=True)
class StemSettings:
    """Raw window (B, T, F) -> tokens (B, P, d_model)."""
    kind: str = "patch_linear"        # a name of registry.STEMS
    d_model: int = 32
    patch_len: int = 4                # patch_linear only
    patch_stride: int = 2             # patch_linear only
    input_scaler: str = "train_std"   # a name of scalers.INPUT_SCALERS ("none" = the raw window as it is)
    dropout: float = 0.1
    cross_input: str = "none"         # a name of cross_coin.CROSS_INPUTS; "relative": after scaling, every bar of a
    #                                   row becomes [own, own - group mean, z in the group, group mean] over the rows
    #                                   of its timestamp (split.cross_section; without the group channel: zeros)
    tail_bars: int = 0                # > 0: a stage writes "x.tail" (B, tail_bars * channels), the last bars of the
    #                                   scaled (and cross-input) window, no parameters: a tower may read it beside h
    #                                   (H14, docs/results/mx-real-4h-002.md: towers that see only h lose what h drops)
    encode: str = "none"              # after the scaler and the cross input, each channel becomes encode_bins values
    #                                   over bins fitted on TRAIN quantiles (P2-3, docs/plans/2026-12-11-priorities.md):
    #                                   "ple" = piecewise-linear encoding (Gorishniy et al. 2022: 1 below the value's
    #                                   bin, its position inside the bin, 0 above; continuous), "slot" = the value in
    #                                   its bin's slot and 0 elsewhere (the owner's [0, value, 0]); "none" = as it is
    encode_bins: int = 12
    input_extra: tuple[str, ...] = ()  # per-window normalised copies of the RAW window (INPUT_EXTRAS), concatenated
    #                                   on the channel axis BESIDE the input scaler's output (owner 2026-12-11, after
    #                                   Round WSTD7: add the window's shape, do not replace the year-anchored state)

    def __post_init__(self):
        INPUT_SCALERS.entry(self.input_scaler)   # an unknown name raises with the known names
        extra = tuple(self.input_extra)
        if any(k not in INPUT_EXTRAS for k in extra) or len(set(extra)) != len(extra):
            raise ValueError(f"StemSettings.input_extra: distinct names of {INPUT_EXTRAS}, got {self.input_extra!r}")
        object.__setattr__(self, "input_extra", extra)
        if self.encode not in ENCODINGS:
            raise ValueError(f"StemSettings.encode: one of {ENCODINGS}, got {self.encode!r}")
        if self.encode != "none" and self.encode_bins < 2:
            raise ValueError(f"StemSettings.encode_bins must be >= 2, got {self.encode_bins}")
        if self.cross_input not in CROSS_INPUTS:
            raise ValueError(f"StemSettings.cross_input: one of {tuple(CROSS_INPUTS)}, got {self.cross_input!r}")
        _positive("StemSettings", d_model=self.d_model, patch_len=self.patch_len, patch_stride=self.patch_stride)
        if self.tail_bars < 0:
            raise ValueError(f"StemSettings.tail_bars must be >= 0, got {self.tail_bars}")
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
    readout: str = "last_mean"        # TRUNK_READOUTS: "last_mean" = Linear(concat(last token, mean token)) + GELU
    #                                   (today); "last" = the last token alone, no layer (owner 2026-12-17: only the
    #                                   last cell, which has seen the whole window, passes to the outputs)
    causal: bool = False              # transformer only: each token attends to itself and the earlier tokens only
    attention: str = "torch"          # TRUNK_ATTENTIONS (transformer only): "relative_gqa" = RelativeGQAttention blocks
    #                                   (pre-norm LayerNorm, GELU feed-forward, as the torch layer; only the attention
    #                                   differs)
    n_kv_heads: int | None = None     # relative_gqa only: K / V heads (None = n_heads = plain multi-head); must divide
    #                                   n_heads
    max_rel_pos: int = 16             # relative_gqa only: the relative distance is clipped to +-max_rel_pos

    def __post_init__(self):
        _positive("TrunkSettings", n_layers=self.n_layers, n_heads=self.n_heads, ffn_mult=self.ffn_mult)
        if self.readout not in TRUNK_READOUTS:
            raise ValueError(f"TrunkSettings.readout: one of {TRUNK_READOUTS}, got {self.readout!r}")
        if self.attention not in TRUNK_ATTENTIONS:
            raise ValueError(f"TrunkSettings.attention: one of {TRUNK_ATTENTIONS}, got {self.attention!r}")
        _positive("TrunkSettings", max_rel_pos=self.max_rel_pos)
        if self.n_kv_heads is not None:
            _positive("TrunkSettings", n_kv_heads=self.n_kv_heads)
            if self.n_heads % self.n_kv_heads:
                raise ValueError(f"TrunkSettings.n_kv_heads {self.n_kv_heads} must divide n_heads {self.n_heads}")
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
    """The four towers (+ the decision tower when heads.decision). Uncertainty, confidence and decision learn in their
    own layers without pushing the trunk. ``split``: "shared" = one tower per group (today); "per_target" = one tower
    per group AND target (``towers.<group>.<target>``, each built from the group's settings), so the heads of a
    target read only that target's towers and no loss of one target reaches another target's parameters."""
    mean: TowerSettings = field(default_factory=TowerSettings)
    uncertainty: TowerSettings = field(default_factory=_own_loss_tower)
    confidence: TowerSettings = field(default_factory=_own_loss_tower)
    classification: TowerSettings = field(default_factory=TowerSettings)
    decision: TowerSettings = field(default_factory=_own_loss_tower)   # built only when heads.decision
    split: str = "shared"             # one of TOWER_SPLITS
    trunk_targets: tuple[str, ...] | None = None   # per_target only: the targets whose towers may send a gradient into
    #                                   the trunk (the others get trunk_grad 0: their towers and heads learn, the trunk
    #                                   does not); None = every target, as today (owner 2026-12-20: close only)

    def __post_init__(self):
        if self.split not in TOWER_SPLITS:
            raise ValueError(f"TowersSettings.split: one of {TOWER_SPLITS}, got {self.split!r}")
        if self.trunk_targets is not None:
            object.__setattr__(self, "trunk_targets", _tuple(self.trunk_targets))
            bad = [t for t in self.trunk_targets if t not in TARGET_COLUMNS]
            if bad or not self.trunk_targets or self.split != "per_target":
                raise ValueError(f"TowersSettings.trunk_targets: a non-empty subset of {TARGET_COLUMNS} and only with "
                                 f"split 'per_target' (a shared tower serves every target), got {self.trunk_targets!r} "
                                 f"with split {self.split!r}")


@dataclass(frozen=True)
class HeadSettings:
    """What the heads emit and the NIG parametrisation."""
    targets: tuple[str, ...] = tuple(TARGET_COLUMNS)
    classification: bool = True       # a binary classification head per target
    ordered_means: bool = False       # mu_high = mu_close + softplus, mu_low = mu_close - softplus (all 3 targets
    #                                   only; it inverted the close mean on real data, mx-real-4h-001, H10)
    decision: bool = False            # a decision head: 3 logits per row (long, short, flat) from its own tower
    nu_min: float = 0.1
    alpha_min: float = 2.0
    beta_min: float = 0.01
    label_scale: str | None = FITTED_SCALE   # "train_std": s fitted on the train labels (scalers.fit_scalers); or None
    unc_max: float = 20.0
    mean_layer: str = "linear"        # the mean head's last layer: "linear" or "bayes" (BayesLinear, eval epistemic)
    mean_init: str = "torch"          # the mean head's last layer at the start: MEAN_INITS ("zero": mean 0 everywhere)
    mean_scale: str = "label"         # the unit of the mean head's output: MEAN_SCALES ("own_sd": x the row's own sd)
    mean_center: str = "none"         # MEAN_CENTERS ("group_median": mu minus its timestamp's median, no market level)

    def __post_init__(self):
        object.__setattr__(self, "targets", _tuple(self.targets))
        bad = [t for t in self.targets if t not in TARGET_COLUMNS]
        if bad or not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError(f"HeadSettings.targets: distinct names among {TARGET_COLUMNS}, got {self.targets}")
        if self.label_scale is not None and self.label_scale != FITTED_SCALE:
            raise ValueError(f"HeadSettings.label_scale: None or {FITTED_SCALE!r}, got {self.label_scale!r}")
        _positive("HeadSettings", nu_min=self.nu_min, alpha_min=self.alpha_min, beta_min=self.beta_min,
                  unc_max=self.unc_max)
        if self.mean_layer not in MEAN_LAYERS:
            raise ValueError(f"HeadSettings.mean_layer: one of {MEAN_LAYERS}, got {self.mean_layer!r}")
        if self.mean_init not in MEAN_INITS:
            raise ValueError(f"HeadSettings.mean_init: one of {MEAN_INITS}, got {self.mean_init!r}")
        plain_layer = self.mean_layer == MEAN_LAYERS[0]           # a plain nn.Linear last layer
        if self.mean_init != MEAN_INITS[0] and not plain_layer:
            raise ValueError("HeadSettings.mean_init 'zero' needs mean_layer 'linear'")
        if self.mean_scale not in MEAN_SCALES:
            raise ValueError(f"HeadSettings.mean_scale: one of {MEAN_SCALES}, got {self.mean_scale!r}")
        if self.mean_scale != MEAN_SCALES[0] and (self.ordered_means or not plain_layer):
            raise ValueError("HeadSettings.mean_scale 'own_sd' needs ordered_means False and mean_layer 'linear'")
        if self.mean_center not in MEAN_CENTERS:
            raise ValueError(f"HeadSettings.mean_center: one of {MEAN_CENTERS}, got {self.mean_center!r}")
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
    reads_h: str = "h"                # the Flow entry the objective's head reads: "h" (trunk) or "h.moe" (experts on)

    def __post_init__(self):
        _positive("TrunkObjectiveSettings", width=self.width, ridge_l2=self.ridge_l2, eps=self.eps)
        if self.reads_h not in OBJECTIVE_READS:
            raise ValueError(f"TrunkObjectiveSettings.reads_h: one of {OBJECTIVE_READS}, got {self.reads_h!r}")
        if self.target not in TARGET_COLUMNS:
            raise ValueError(f"TrunkObjectiveSettings.target: one of {TARGET_COLUMNS}, got {self.target!r}")


@dataclass(frozen=True)
class RegimeSettings:
    """The regime statistics the router reads (stage only built when experts.n_routed > 0)."""
    kind: str = "window_stats"        # a name of registry.REGIME_INPUTS
    channels: tuple[int, ...] = ()    # feature indices of the scaled input; () = all
    recent_bars: int = 4              # window_stats: the mean over the last this-many bars
    vol_bars: int = 0                 # the first block: 0 = std over the whole window; k = rms over the last k bars
    #                                   (the CURRENT regime; on E5 k = 8 tells it best, results mx7-e5-001)

    def __post_init__(self):
        object.__setattr__(self, "channels", _tuple(self.channels))
        if self.recent_bars < 1 or self.vol_bars < 0 or any(c < 0 for c in self.channels):
            raise ValueError(f"RegimeSettings: recent_bars >= 1, vol_bars >= 0 and channels >= 0 are required "
                             f"(got {self})")


@dataclass(frozen=True)
class RouterSettings:
    """Row -> experts routing."""
    kind: str = "softmax_topk"        # a name of registry.ROUTERS
    top_k: int = 1                    # softmax_topk: experts per row (= n_routed: dense soft mixture)
    bias_rate: float = 0.001          # softmax_topk: step of the selection-only load-balancing bias
    z_loss: float = 0.0               # softmax_topk: weight of mean(logsumexp(logits)^2) (0 = off)
    read_h: bool = False              # also read h.detach() (the allowlist of router reads: regime, h)

    def __post_init__(self):
        if self.top_k < 1 or self.bias_rate < 0 or self.z_loss < 0:
            raise ValueError(f"RouterSettings: top_k >= 1, bias_rate >= 0 and z_loss >= 0 are required (got {self})")


@dataclass(frozen=True)
class ExpertsSettings:
    """Experts between the trunk and the towers. n_routed = 0: no expert stage at all (the plain model)."""
    n_shared: int = 1                 # always-on experts, weight 1 / n_shared
    n_routed: int = 0
    depth: int = 1
    width: int = 32
    dropout: float = 0.1

    def __post_init__(self):
        if (self.n_shared < 0 or self.n_routed < 0 or self.depth < 1 or self.width < 1
                or not 0.0 <= self.dropout < 1.0):
            raise ValueError(f"ExpertsSettings: n_shared >= 0, n_routed >= 0, depth >= 1, width >= 1 and dropout in "
                             f"[0, 1) are required (got {self})")


@dataclass(frozen=True)
class WTASettings:
    """Winner-takes-all decision experts (model/modular/wta.py). n_experts = 0: today's one decision tower and head.
    Otherwise heads.decision is K decision experts (+ n_noise noise experts) and a gate, built from towers.decision."""
    n_experts: int = 0
    n_noise: int = 0

    def __post_init__(self):
        if self.n_experts < 0 or self.n_experts == 1 or self.n_noise not in (0, 1) or (self.n_noise and
                                                                                       not self.n_experts):
            raise ValueError(f"WTASettings: n_experts 0 or >= 2, n_noise 0 or 1 (and only with experts), got {self}")


@dataclass(frozen=True)
class BayesSettings:
    """The Bayesian layers (heads.mean_layer "bayes", tower kind "bayes_mlp"); prior N(0, prior_sd^2) per weight."""
    prior_sd: float = 1.0
    init_sd: float = 1e-3             # the posterior sd at the start of training

    def __post_init__(self):
        _positive("BayesSettings", prior_sd=self.prior_sd, init_sd=self.init_sd)


@dataclass(frozen=True)
class ModularSettings:
    """The whole modular model."""
    stem: StemSettings = field(default_factory=StemSettings)
    trunk: TrunkSettings = field(default_factory=TrunkSettings)
    towers: TowersSettings = field(default_factory=TowersSettings)
    heads: HeadSettings = field(default_factory=HeadSettings)
    regime: RegimeSettings = field(default_factory=RegimeSettings)
    router: RouterSettings = field(default_factory=RouterSettings)
    experts: ExpertsSettings = field(default_factory=ExpertsSettings)
    trunk_objective: TrunkObjectiveSettings = field(default_factory=TrunkObjectiveSettings)
    bayes: BayesSettings = field(default_factory=BayesSettings)
    wta: WTASettings = field(default_factory=WTASettings)

    def __post_init__(self):
        if self.wta.n_experts and not self.heads.decision:
            raise ValueError("wta.n_experts > 0 needs heads.decision (the experts are decision experts)")
        if self.towers.trunk_targets is not None and not set(self.towers.trunk_targets) <= set(self.heads.targets):
            raise ValueError(f"towers.trunk_targets {self.towers.trunk_targets} must be among heads.targets "
                             f"{self.heads.targets}")
        if self.towers.split == "per_target" and self.heads.ordered_means:
            raise ValueError("towers.split 'per_target' with heads.ordered_means: the ordering (high >= close >= low) "
                             "couples the targets' means, so no target would own its parameters; set "
                             "heads.ordered_means False")

    @classmethod
    def from_dict(cls, d: dict, *, strict: bool = True) -> "ModularSettings":
        return cfg.from_dict(cls, d, strict=strict)

    def to_dict(self) -> dict:
        return cfg.to_dict(self)

    def updated(self, patch: dict | None = None, /, **changes) -> "ModularSettings":
        """A copy with `patch` applied: ``s.updated({"towers.mean.width": 64, "trunk.kind": "gru"})``."""
        return cfg.updated(self, patch, **changes)
