"""PURPOSE: The trainer config schema: ``validate_trainer_config`` (unknown keys raise), ``resolve_targets`` /
    ``resolve_loss`` (defaults filled once) and ``targets_config``, the ONE builder of the targets (from HeadSpec).
TAGS: trainer config, strict config, validate, targets_config, HeadSpec, task config_keys, loss defaults, did you mean
PITFALLS: validation and resolution NEVER change the dict they read: ``Trainer.config`` is hashed into the RunIdentity,
    so a default filled into it would orphan every existing checkpoint (tests/trainer/test_trainer_config_pins.py).
    ``LOSS_DEFAULTS`` / ``TARGET_DEFAULTS`` are pinned defaults (decision file); a task option's default lives in
    ``TASK_REGISTRY`` (``default_options``), not here.

Trainer config shape: ``{"targets": {name: target}, "loss": {...}, optional "constraints": [], optional
"objectives": {...}}`` (branched training, ``trainer.objectives``; absent = the per-target losses as before)
(constraints are not implemented: a non-empty list raises NotImplementedError; the empty list is accepted because
it is hashed). A target needs
``true_key``, ``task_type`` and ``output_keys``; it may carry ``loss_weight``, ``flood_level`` and the options
registered as the task's ``config_keys``. ``loss`` may carry ``use_uncertainty_weighting`` (Kendall),
``uncertainty_weighting_exclude_task_types`` (Kendall weights only the OTHER task types; the excluded ones are added
unweighted), ``schedules``, ``constraints`` (must be empty), ``balance`` (a ``trainer.loss_balance.LOSS_BALANCERS``
name, FX2),
``kendall_init_logvar`` (the initial Kendall log-variance, FX2) and ``cross_section`` / ``cross_section_weight`` (a
``trainer.cross_section_loss.CROSS_SECTION_LOSSES`` name and the weight of that term, D-032), ``base_loss_weight``
(the weight of the NIG / class loss while that term is on: 1.0 = as before, 0.0 = the term alone; DY1) and
``direction_balance`` / ``direction_balance_targets`` (the weight of ``trainer.direction_balance`` and the names of the
two-sided targets it reads, D-032). Every lambda variable
a target names (``lambda_reg_var``, ``lambda_calib_var``) must be a scheduled variable.
"""

from nig_timenet_torch.core.registry import unknown_names_text
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.trainer.tasks import TASK_REGISTRY, with_defaults

__all__ = ["validate_trainer_config", "resolve_targets", "resolve_loss", "targets_config", "LOSS_DEFAULTS",
           "TARGET_DEFAULTS"]

TOP_KEYS = ("targets", "loss", "constraints", "objectives")
LOSS_KEYS = ("use_uncertainty_weighting", "uncertainty_weighting_exclude_task_types", "schedules", "constraints",
             "balance", "kendall_init_logvar", "cross_section", "cross_section_weight", "direction_balance",
             "direction_balance_targets", "base_loss_weight")
TARGET_REQUIRED = ("true_key", "task_type", "output_keys")
TARGET_OPTIONAL = ("loss_weight", "flood_level")
#: the value of each ``loss`` key a config leaves out (the TF trainer's ``.get`` defaults)
LOSS_DEFAULTS = {"use_uncertainty_weighting": False, "uncertainty_weighting_exclude_task_types": ["evidential"],
                 "schedules": {}, "constraints": [], "balance": "none", "kendall_init_logvar": 0.0,
                 "cross_section": "none", "cross_section_weight": 1.0, "direction_balance": 0.0,
                 "direction_balance_targets": [], "base_loss_weight": 1.0}
#: the value of each target-level key a config leaves out
TARGET_DEFAULTS = {"loss_weight": 1.0, "flood_level": None}


def _unknown(where: str, keys, known) -> ValueError:
    return ValueError(f"{where}: unknown key(s) {unknown_names_text(keys, known)}. Known keys: {sorted(known)}")


def _check_keys(where: str, d, known) -> None:
    if not isinstance(d, dict):
        raise TypeError(f"{where} must be a dict, got {type(d).__name__}")
    extra = [k for k in d if k not in known]
    if extra:
        raise _unknown(where, extra, known)


def validate_trainer_config(cfg: dict) -> None:
    """Raise ValueError (unknown key, missing key, a lambda variable that is not scheduled) or UnknownNameError (task
    type) for a malformed trainer config; return None and change nothing otherwise."""
    _check_keys("trainer config", cfg, TOP_KEYS)
    for k in ("targets", "loss"):
        if k not in cfg:
            raise ValueError(f"trainer config lacks {k!r}")
    _check_keys("trainer config['loss']", cfg["loss"], LOSS_KEYS)
    if "objectives" in cfg and not isinstance(cfg["objectives"], dict):   # resolved against the model by the Trainer
        raise TypeError("trainer config['objectives'] must be a dict (trainer.objectives.resolve_objectives)")
    for where, constraints in (("trainer config", cfg), ("trainer config['loss']", cfg["loss"])):
        if "constraints" in constraints and constraints["constraints"]:
            raise NotImplementedError(f"{where}: output constraints are not implemented; 'constraints' must be [] (the "
                                      f"key stays only because the config dict is hashed into the RunIdentity)")
    schedules = cfg["loss"]["schedules"] if "schedules" in cfg["loss"] else LOSS_DEFAULTS["schedules"]
    _check_keys("trainer config['loss']['schedules']", schedules, set(schedules))  # must be a dict
    for name, target in cfg["targets"].items():
        where = f"trainer config target {name!r}"
        if not isinstance(target, dict):
            raise TypeError(f"{where} must be a dict, got {type(target).__name__}")
        missing = [k for k in TARGET_REQUIRED if k not in target]
        if missing:
            raise ValueError(f"{where} lacks {missing}")
        entry = TASK_REGISTRY.entry(target["task_type"])  # unknown task type raises UnknownNameError
        _check_keys(where + f" (task_type {target['task_type']!r})", target,
                    {*TARGET_REQUIRED, *TARGET_OPTIONAL, *entry.meta["config_keys"]})
        resolved = with_defaults(target["task_type"], target)
        used = [v for v in ("lambda_reg_var", "lambda_calib_var") if v in resolved
                and (v == "lambda_reg_var" or resolved["use_calibration_loss"])]
        for var in used:
            if resolved[var] not in schedules:
                raise ValueError(f"{where}: {var}={resolved[var]!r} is not a scheduled variable; "
                                 f"loss.schedules has {sorted(schedules)}")


def resolve_targets(cfg: dict) -> dict:
    """{target name: target config with the base and task defaults filled}; a new dict, ``cfg`` is not changed."""
    return {name: {**TARGET_DEFAULTS, **with_defaults(t["task_type"], t)} for name, t in cfg["targets"].items()}


def resolve_loss(cfg: dict) -> dict:
    """``cfg['loss']`` with ``LOSS_DEFAULTS`` filled (a new dict, ``cfg`` is not changed)."""
    return {**LOSS_DEFAULTS, **cfg["loss"]}


def targets_config(head_types: dict, *, options_by_kind: dict | None = None) -> dict:
    """{head name: target config} for ``head_types = {price target: [head kind, ...]}``, every entry derived from the
    kind's HeadSpec (``true_key`` = label key, ``task_type``, ``output_keys``) plus ``options_by_kind[kind]``
    (per-target options such as ``label_smoothing``); an option the head's task does not register raises."""
    options = options_by_kind or {}
    used = {kind for kinds in head_types.values() for kind in kinds}
    if set(options) - used:
        raise ValueError(f"options_by_kind names head kind(s) {sorted(set(options) - used)} "
                         f"that head_types does not use")
    out = {}
    for target, kinds in head_types.items():
        for kind in kinds:
            spec = head_spec(kind, target)
            if spec.name in out:
                raise ValueError(f"two heads share the name {spec.name!r}")
            cfg = {"true_key": spec.label_key, "task_type": spec.task_type, "output_keys": spec.output_keys,
                   **(options[kind] if kind in options else {})}
            _check_keys(f"options of head {spec.name!r} (task_type {spec.task_type!r})", cfg,
                        {*TARGET_REQUIRED, *TARGET_OPTIONAL, *TASK_REGISTRY.entry(spec.task_type).meta["config_keys"]})
            out[spec.name] = cfg
    return out
