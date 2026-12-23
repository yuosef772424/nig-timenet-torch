"""Modular model presets

PURPOSE: Named patches (dotted keys) for ModularSettings.updated, composed in order like data/presets.py: small
    (defaults), coupled, gru, difficulty, branched (a branch per target and loss), tail4, experts, tiny (tests).
TAGS: presets, modular model, settings, dotted keys, coupled, branched, tiny
PITFALLS: a preset is a patch, not a full config: unknown keys raise when applied; later presets win over earlier
    ones on the same key.
"""

from nig_timenet_torch.model.modular.settings import TOWER_NAMES, ModularSettings

__all__ = ["PRESETS", "preset"]

_MOE = {f"towers.{n}.reads": ("h.moe",) for n in (*TOWER_NAMES, "decision")}

PRESETS = {
    "small": {},
    "coupled": {f"towers.{n}.trunk_grad": 1.0 for n in TOWER_NAMES},
    "gru": {"trunk.kind": "gru"},
    "bayes_last": {"heads.mean_layer": "bayes"},
    "bayes_tower": {"towers.mean.kind": "bayes_mlp"},
    "difficulty": {"trunk_objective.kind": "difficulty"},
    # the owner's isolation rule (plan 3.0): one tower and head set per target, no tower pushes the trunk (the trunk
    # learns from its own difficulty objective only), a decision branch; the means are not ordered (it inverts close)
    # OLD, for reruns (owner 2026-12-23): no direction loss reaches the stem or the trunk; new rounds use "direct"
    "branched": {"towers.split": "per_target", **{f"towers.{n}.trunk_grad": 0.0 for n in (*TOWER_NAMES, "decision")},
                 "heads.ordered_means": False, "trunk_objective.kind": "difficulty", "heads.decision": True},
    # H14 (docs/results/mx-real-4h-002.md): every tower also reads the last 4 bars of the scaled input ("x.tail", no
    # parameters, no gradient to the trunk), so a branched tower is not limited to what the trunk's objective keeps
    # winner-takes-all decision experts (model/modular/wta.py; docs/plans/2026-12-10-noise-experts.md): with branched
    "wta4": {"wta.n_experts": 4},
    "wtan4": {"wta.n_experts": 4, "wta.n_noise": 1},
    "tail4": {"stem.tail_bars": 4, **{f"towers.{n}.reads": ("h", "x.tail") for n in (*TOWER_NAMES, "decision")}},
    # the repair of the blind audit (docs/audit/2026-12-22-blind-audit): one score is trained, selected and traded (the
    # close mean, no decision head); every tower reads the whole scaled window (32 bars) with its order kept; the trunk
    # is only the volatility model of the risk weight, a flat mlp. Use with "relative" and the training options of
    # docs/audit/2026-12-22-direct/PREREGISTERED.md
    "direct": {"towers.split": "per_target", "heads.ordered_means": False, "heads.decision": False,
               "trunk_objective.kind": "difficulty", "trunk.kind": "mlp", "trunk.n_layers": 1, "stem.tail_bars": 32,
               **{f"towers.{n}.{k}": v for n in TOWER_NAMES
                  for k, v in (("kind", "skip_mlp"), ("reads", ("x.tail",)), ("trunk_grad", 0.0))}},
    "relative": {"stem.cross_input": "relative"},   # each coin against its timestamp's cross-section (panel runs)
    # owner 2026-12-17: causal attention and the last token alone as the trunk's output (no readout layer)
    "causal_last": {"trunk.causal": True, "trunk.readout": "last"},
    # XSCENTER (docs/results/balance-collapse-004.md): for a RELATIVE-target panel run, every NIG mean relative to its
    # timestamp's median (lean 0 by construction, IC unchanged); not for an absolute target, not with stacked seeds
    "xs_center": {"heads.mean_center": "group_median"},
    # owner 2026-12-20: a 4-layer trunk (not causal) that learns from the CLOSE targets' towers only; high and low keep
    # their towers, heads and losses (outputs and tests unchanged) but send no gradient into the trunk
    "close_trunk": {"trunk.n_layers": 4, "trunk.causal": False, "towers.split": "per_target",
                    "towers.trunk_targets": ("close",)},
    "tiny": {"stem.d_model": 8, "towers.mean.width": 8, "towers.uncertainty.width": 8,
             "towers.confidence.width": 8, "towers.classification.width": 8, "towers.decision.width": 8,
             "trunk.n_layers": 1},
    # routed experts (MX6): the towers read the expert stage's output
    "moe2": {**_MOE, "experts.n_routed": 2, "router.top_k": 1},
    "moe4": {**_MOE, "experts.n_routed": 4, "router.top_k": 2},
    "moe4_dense": {**_MOE, "experts.n_routed": 4, "router.top_k": 4},
    # winner-take-all experts (owner 2026-12-09): the lowest-loss expert trains on the row, the router learns the
    # winner, bias_rate is the step of the handicap that spreads the rows (0 = no balancing)
    "comp2": {**_MOE, "experts.n_routed": 2, "experts.n_shared": 0, "router.kind": "competitive",
              "router.bias_rate": 0.01},
    "comp2_nobal": {**_MOE, "experts.n_routed": 2, "experts.n_shared": 0, "router.kind": "competitive",
                    "router.bias_rate": 0.0},
    "comp2_abs": {**_MOE, "experts.n_routed": 2, "experts.n_shared": 0, "router.kind": "competitive_abs",
                  "router.bias_rate": 0.01},
    "comp4_nobal": {**_MOE, "experts.n_routed": 4, "experts.n_shared": 0, "router.kind": "competitive",
                    "router.bias_rate": 0.0},
    "comp4": {**_MOE, "experts.n_routed": 4, "experts.n_shared": 0, "router.kind": "competitive",
              "router.bias_rate": 0.01},
    "fixed3": {**_MOE, "experts.n_routed": 3, "router.kind": "fixed_regime"},
    # the router reads the market window (panel runs), its recent rms first (fixed_regime bins on it)
    "market": {"regime.kind": "market_stats", "regime.vol_bars": 8},
}


def preset(*names: str, base: ModularSettings | None = None) -> ModularSettings:
    """`base` (default: ModularSettings()) with the named presets applied in order."""
    settings = base or ModularSettings()
    for n in names:
        if n not in PRESETS:
            raise KeyError(f"unknown preset {n!r}; known: {sorted(PRESETS)}")
        settings = settings.updated(PRESETS[n])
    return settings
