"""PURPOSE: The flat model (one row per coin window, NIG regression + binary class head per price target) as run
    steps: inputs, anchors, model settings, trainer, fit settings, one chunked predict per stage.
TAGS: flat run, run steps, trainer config, stage inputs, anchors by name, head kinds, predict stage
PITFALLS: heads come from head_spec / targets_config (never a literal output name); price anchors and last_close are
    taken by column NAME (LAST_COLUMN_INDEX), never by position (the target-mode codec needs ``dataset=``); the
    trainer config must stay byte-equal to the baseline's (it is hashed into the RunIdentity,
    tests/pins/trainer_config.json); ``path_close`` (n, K) joins the label dict only when the artifact has it.
SOURCE: ported from feat/ar-stream aa0f3dd (workflow/flat_run.py); changes: trainer config from
    trainer.targets.targets_config (not flat_trainer_config), price targets read from the artifact, predict per stage.
"""

import copy

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.costs import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.core.label_time import EXTREME_KEYS, PATH_KEY, TRAIL_VOL_KEY
from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX, TARGET_COLUMNS, TS_COL
from nig_timenet_torch.data_io.asset_index import asset_ids, row_coins
from nig_timenet_torch.data_io.target_codec import TARGET_CODECS, anchor_column
from nig_timenet_torch.model.architectures import ModelSettings, build_model
from nig_timenet_torch.model.heads import AUX_TASK_TYPES, head_spec
from nig_timenet_torch.trainer.batch_set import representative_batches
from nig_timenet_torch.trainer.groups import group_chunks, row_groups
from nig_timenet_torch.trainer.identity import RunIdentity
from nig_timenet_torch.trainer.objectives import OBJECTIVE_TERMS
from nig_timenet_torch.trainer.schedules import LrSettings
from nig_timenet_torch.trainer.switches import param_groups
from nig_timenet_torch.trainer.targets import targets_config
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from nig_timenet_torch.workflow.prediction_table import predict_table, table_meta
from nig_timenet_torch.workflow.run_common import decode_anchors, input_keys, price_targets
from nig_timenet_torch.workflow.settings import RunSettings, TrainSettings

__all__ = ["HEAD_KINDS", "LAMBDA_SCHEDULES", "anchors_by_name", "flat_inputs", "model_settings", "trainer_config",
           "make_trainer", "trainer_for_model", "fit_settings_of", "predict_stage", "epoch_line", "row_coins",
           "batch_set"]

HEAD_KINDS = ("nig_regression", "binary_classification")
BALANCED_TARGET = "close"   # the price target whose label has both signs (a high / low move has one)
LAMBDA_SCHEDULES = {"lambda_reg": {"start": 0.0, "end": 0.05, "warmup_epochs": 5, "schedule": "linear"},
                    "lambda_calib": {"start": 0.0, "end": 0.1, "warmup_epochs": 5, "schedule": "cosine"}}


def anchors_by_name(last_candles: np.ndarray, idx: np.ndarray, targets, codec_state: dict | None = None, *,
                    dataset: dict | None = None) -> dict:
    """{target: what the codec decodes against}, picked by column NAME, never by position: the codec's
    ``anchor_column`` (own last price ``last_<target>`` for "return", ``last_close`` for "logret_close"); without
    ``codec_state`` the own last price. The target-mode codec (any other ``reg_target_mode``) needs the ``dataset``
    (window bases, centres) and gives (n, 2) rows ``[anchor, slope]`` (``run_common.decode_anchors``, evaluation:
    no truth enters)."""
    if codec_state is not None and dataset is not None:
        return decode_anchors(dataset, idx, targets, codec_state)
    if codec_state is not None and getattr(TARGET_CODECS[codec_state["mode"]], "row_anchors", False):
        raise ValueError(f"the {codec_state['target_mode']!r} codec decodes with the dataset's window bases and "
                         "centres: pass dataset=")
    lc = np.asarray(last_candles)
    col = (lambda t: f"last_{t}") if codec_state is None else (lambda t: anchor_column(codec_state, t))
    return {t: lc[idx, LAST_COLUMN_INDEX[col(t)]] for t in targets}


def batch_set(dataset: dict, idx: np.ndarray, batch_size: int, seed: int) -> list[np.ndarray]:
    """The representative batch set (MODEL_DEV_PROTOCOL section 1) of the rows ``idx``, as positions into them."""
    times = np.asarray(dataset["last_candles"])[np.asarray(idx), TS_COL].astype(np.int64)
    return representative_batches(row_coins(dataset, idx).astype(str), times, batch_size, seed=seed)


def time_ids(dataset: dict, idx: np.ndarray) -> np.ndarray:
    """The timestamp id of the rows ``idx``: the rank of the row's time among all times of the dataset (so an id means
    the same timestamp in every split); below 2^24, exact in float32."""
    times = np.asarray(dataset["last_candles"])[:, TS_COL].astype(np.int64)
    ids = np.searchsorted(np.unique(times), times[np.asarray(idx)])
    if len(ids) and ids.max() >= 2 ** 24:
        raise ValueError("more than 2^24 distinct timestamps: the id does not fit a float32 channel")
    return ids


#: TrainSettings.batch_by -> the group key of a row from its timestamp (int64 ns UTC); "rows" has none
BATCH_KEYS = {"timestamp": lambda ts: ts, "day": lambda ts: ts // 86_400_000_000_000}


def batch_groups(dataset: dict, idx: np.ndarray, batch_by: str) -> torch.Tensor | None:
    """The group id (int64) of every row ``idx`` for ``batch_by`` (one group = one training batch: all rows of one
    timestamp or one UTC day); None for "rows" (row batches)."""
    if batch_by not in BATCH_KEYS:
        return None
    ts = np.asarray(dataset["last_candles"])[np.asarray(idx), TS_COL].astype(np.int64)
    return torch.as_tensor(BATCH_KEYS[batch_by](ts), dtype=torch.int64)


def flat_inputs(dataset: dict, idx: np.ndarray, time_channel: bool = False, coin_channel: bool = False,
                timeframes: tuple = ()) -> tuple[torch.Tensor, dict]:
    """(x (n, T, F), {label_key: (n,)}) of the dataset rows ``idx``, float32, on the CPU; the heads are the artifact's
    price targets x ``HEAD_KINDS`` (label keys from ``head_spec``). ``time_channel``: x gets one more channel, the
    row's timestamp id repeated over the window (model/cross_coin.py, trainer/groups.py read it); ``coin_channel``: one
    more channel BEFORE it, the row's asset index (model/snapshot.py reads it). ``timeframes``
    (``LoaderSettings.input_timeframes``): () = the artifact's one frame; else the named frames' windows side by side
    on the channel axis, in that order (F = 3 per frame)."""
    xs = [torch.as_tensor(np.asarray(dataset[k])[idx], dtype=torch.float32) for k in input_keys(dataset, timeframes)]
    x = xs[0] if len(xs) == 1 else torch.cat(xs, dim=-1)
    if coin_channel:   # before the timestamp channel (the trainer reads the LAST channel as the group)
        cid = torch.as_tensor(asset_ids(dataset, idx), dtype=torch.float32)
        x = torch.cat([x, cid[:, None, None].expand(-1, x.shape[1], 1)], dim=-1)
    if time_channel:
        gid = torch.as_tensor(time_ids(dataset, idx), dtype=torch.float32)
        x = torch.cat([x, gid[:, None, None].expand(-1, x.shape[1], 1)], dim=-1)
    keys = [head_spec(kind, t).label_key for t in price_targets(dataset) for kind in HEAD_KINDS]
    y = {k: torch.as_tensor(np.asarray(dataset[k])[idx], dtype=torch.float32) for k in keys}
    if PATH_KEY in dataset:      # path labels (TargetSettings.path_bars = K > 0): (n, K), the same rows as every label
        y[PATH_KEY] = torch.as_tensor(np.asarray(dataset[PATH_KEY])[idx], dtype=torch.float32)
    for key in (*EXTREME_KEYS, TRAIL_VOL_KEY):     # data.path_labels --extremes / --trail, only when present
        if key in dataset:
            y[key] = torch.as_tensor(np.asarray(dataset[key])[idx], dtype=torch.float32)
    return x, y


def model_settings(base: ModelSettings, targets: tuple[str, ...]) -> ModelSettings:
    """``base`` with ``price_targets`` / ``head_types`` overridden only for a target set that is not the default
    three (so the default run keeps its identity fingerprint)."""
    if targets == tuple(TARGET_COLUMNS):
        return base
    overrides = {**base.overrides, "price_targets": list(targets),
                 "head_types": {t: list(HEAD_KINDS) for t in targets}}
    return ModelSettings(base.architecture, overrides)


def trainer_config(targets, label_smoothing: float, train: TrainSettings | None = None, *,
                   aux_kinds: dict | None = None, cost_per_side: float = DEFAULT_COST_PER_SIDE,
                   aux_options: dict | None = None) -> dict:
    """The oracle's trainer config (reference/data_default/config.json) with the run's label smoothing; the per-target
    part comes from ``trainer.targets.targets_config`` (HeadSpec), only the options are the run's. ``train`` carries
    the D-021 loss switches; a switch at its default leaves the config byte-equal to the baseline's (pinned).
    ``aux_kinds`` ({target: [kind]}, the model's ``aux_kinds``; LS1): the auxiliary heads' targets join with a fixed
    loss weight (``train.aux_loss_weight``, never Kendall), the side payoffs net of ``cost_per_side`` per side;
    ``aux_options`` ({head kind: options}, the model's ``aux_options``) adds the model's own options to a kind."""
    t = train or TrainSettings()
    options = {"nig_regression": {"use_calibration_loss": True, "lambda_reg_var": "lambda_reg",
                                  "lambda_calib_var": "lambda_calib"},
               "binary_classification": {"binary": True, "label_smoothing": label_smoothing}}
    if t.class_loss_weight != TrainSettings.class_loss_weight:
        options["binary_classification"]["loss_weight"] = t.class_loss_weight
    if t.beta_nll != TrainSettings.beta_nll or t.beta_nll_normalize != TrainSettings.beta_nll_normalize:
        options["nig_regression"].update(beta_nll=t.beta_nll, beta_nll_normalize=t.beta_nll_normalize)
    schedules = copy.deepcopy(LAMBDA_SCHEDULES)
    schedules["lambda_reg"]["end"] = t.lambda_reg_end
    schedules["lambda_calib"]["end"] = t.lambda_calib_end
    loss = {"use_uncertainty_weighting": t.uncertainty_weighting,
            "uncertainty_weighting_exclude_task_types": ["evidential"], "schedules": schedules}
    if t.loss_balance != TrainSettings.loss_balance:          # FX2 switches: only when set (config pinned)
        loss["balance"] = t.loss_balance
    if t.kendall_init_logvar != TrainSettings.kendall_init_logvar:
        loss["kendall_init_logvar"] = t.kendall_init_logvar
    if t.cross_section_loss != TrainSettings.cross_section_loss:      # D-032: only when set (config pinned)
        loss.update(cross_section=t.cross_section_loss, cross_section_weight=t.cross_section_weight)
        if t.base_loss_weight != TrainSettings.base_loss_weight:     # DY1: only when set (config pinned)
            loss["base_loss_weight"] = t.base_loss_weight
    if t.direction_balance != TrainSettings.direction_balance:        # D-032: the close heads are the two-sided ones
        loss.update(direction_balance=t.direction_balance, direction_balance_targets=[
            head_spec(kind, c).name for c in targets if c == BALANCED_TARGET for kind in HEAD_KINDS])
    kinds = {t_: list(HEAD_KINDS) for t_ in targets}
    for t_, extra in (aux_kinds or {}).items():   # LS1: only when the model has auxiliary heads (config pinned)
        kinds[t_] = kinds[t_] + list(extra)
        loss["uncertainty_weighting_exclude_task_types"] = ["evidential", *AUX_TASK_TYPES]
        side = {"loss_weight": t.aux_loss_weight, "cost_per_side": cost_per_side}
        if t.aux_variance_weight:
            nig = head_spec("nig_regression", t_).output_keys
            side.update(variance_weight=t.aux_variance_weight, nig_keys={k: nig[k] for k in ("nu", "alpha", "beta")})
        options.update({"side_payoff": side,
                        "upper_quantile": {"loss_weight": t.aux_loss_weight, "quantile": t.aux_quantile},
                        "difficulty": {"loss_weight": t.aux_loss_weight, **(aux_options or {}).get("difficulty", {})}})
    used = {k for ks in kinds.values() for k in ks}
    cfg = {"targets": targets_config(kinds, options_by_kind={k: v for k, v in options.items() if k in used}),
           "loss": loss, "constraints": []}
    if t.objectives != TrainSettings.objectives:      # TR: branched training (only when set: config pinned)
        cfg["objectives"] = branched_objectives(t, loss, cost_per_side)
    return cfg


#: the cross-section loss that becomes a rank term of each mean objective under branched training
RANK_CROSS_SECTION = "rank_ic"


#: the decision terms whose options every branched config carries (configs before 2026-12-17 stay byte-equal)
ALWAYS_OPTIONED = ("payoff", "path_direction")


def _term_cost(kind: str, cost: dict) -> dict:
    """The cost option for a decision term that takes one (its registered options name ``cost_per_side``)."""
    return cost if "cost_per_side" in OBJECTIVE_TERMS.entry(kind).meta["options"] else {}


def branched_objectives(t: TrainSettings, loss: dict, cost_per_side: float) -> dict:
    """The trainer config's ``objectives`` section of ``TrainSettings.objectives`` (trainer.objectives); moves the
    mixing switches out of ``loss`` (Kendall off; the rank term of the cross-section loss into each mean objective)."""
    loss["use_uncertainty_weighting"] = False
    rank = 0.0
    if loss.pop("cross_section", TrainSettings.cross_section_loss) == RANK_CROSS_SECTION:
        rank = float(loss.pop("cross_section_weight", 1.0))
    loss.pop("cross_section_weight", None)
    cost = {"cost_per_side": cost_per_side}
    given = t.decision_options or {}
    terms = t.decision_loss.split("+")
    return {"preset": t.objectives, "options": {
        "rank_ic_weight": rank, "decision": dict.fromkeys(terms, 1.0),
        **{f"{k}_options": {**cost, **(given[k] if k in given else {})} for k in ALWAYS_OPTIONED},
        **{f"{k}_options": {**_term_cost(k, cost), **given.get(k, {})} for k in terms if k not in ALWAYS_OPTIONED},
        **({"target_options": t.target_options} if t.target_options else {}),
        **({"trunk_joins": t.trunk_joins} if t.trunk_joins else {})}}


def make_trainer(settings: RunSettings, ms: ModelSettings, targets, seq_len: int, n_features: int,
                 device: torch.device) -> Trainer:
    """A new model and Trainer (seed the RNG before calling for a reproducible init). The optimizer's parameter groups
    come from ``trainer.switches.param_groups`` (``all_params`` = one group, as before D-021)."""
    model = build_model(ms, seq_len, n_features - int(settings.split.cross_section)).to(device)
    trainer = _trainer(settings, model, targets)
    trainer.group_channel = settings.split.cross_section
    trainer.amp_dtype = amp_dtype(settings.train.amp, device)
    if settings.train.compile and device.type in ("cuda", "tpu"):
        # the whole forward + loss (and through AOT autograd its backward): the model alone saved nothing, most ops are
        # in the loss (docs/audit/2026-12-07-speed/PLAN.md); the model and its state_dict keys are untouched
        trainer.compute_losses = compile_losses(trainer.compute_losses, settings.train.compile, device.type)
    return trainer


def compile_losses(fn, mode: str, device_type: str = "cuda"):
    """``torch.compile`` of the forward + loss, without donated buffers: the epoch diagnostics (trainer/trace.py,
    loss_balance, branch_audit) take several gradients of one loss with retain_graph=True, which a donating compiled
    backward refuses (Y365's first run, 2026-12-07). On a TPU the backend is torch_tpu's ``"tpu"`` (XLA; ``mode`` is
    an inductor setting and is not passed)."""
    import torch._functorch.config as functorch_config
    functorch_config.donated_buffer = False
    if device_type == "tpu":
        return torch.compile(fn, backend="tpu", dynamic=False)
    return torch.compile(fn, mode=mode, dynamic=True)


def amp_dtype(amp: str, device: torch.device) -> torch.dtype | None:
    """TrainSettings.amp -> the autocast dtype (None = fp32): "bf16" always, "auto" only on a CUDA GPU of compute
    capability >= 8 (bf16 tensor cores; the T4 is 7.5 and stays fp32)."""
    if amp == "bf16":
        return torch.bfloat16
    if amp == "auto" and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return None


def _trainer(settings: RunSettings, model, targets) -> Trainer:
    t = settings.train
    cfg = trainer_config(targets, t.label_smoothing, t, aux_kinds=getattr(model, "aux_kinds", None),
                         cost_per_side=settings.evaluation.battery.cost_per_side,
                         aux_options=getattr(model, "aux_options", None))
    return Trainer(model, cfg, selection_metric=t.selection_metric,
                   optimizer=lambda ps: _adamw(param_groups(t.weight_decay_groups, model, ps, t.weight_decay),
                                               t.lr, t.weight_decay))


def _adamw(groups: list[dict], lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW, fused (one kernel for every parameter: speed only, the same update up to rounding) when every parameter
    is on a CUDA device."""
    on_cuda = all(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, fused=True if on_cuda else None)


def trainer_for_model(settings: RunSettings, model, targets) -> Trainer:
    """The Trainer of an ALREADY built model (the experiment layer builds the model through its own provider). The
    model and the trainer config are exactly those of ``make_trainer``; this only separates the two steps."""
    return _trainer(settings, model, targets)


def fit_settings_of(settings: RunSettings) -> FitSettings:
    t = settings.train
    lr = (None if t.lr_schedule == TrainSettings.lr_schedule      # LR1: constant = no schedule (as before)
          else LrSettings(lr_initial=t.lr, lr_min=t.lr * t.lr_min_ratio, kind=t.lr_schedule,
                          total_epochs=max(t.epochs - 1, 1)))   # the last epoch runs at the floor
    return FitSettings(epochs=t.epochs, batch_size=t.batch_size, seed=t.seed, early_stop=t.early_stop, trace=True,
                       grad_clip_norm=t.grad_clip_norm, ema_decay=t.ema_decay, init=t.init,
                       steps_per_execution=t.steps_per_execution, batch_by=t.batch_by, batch_order=t.batch_order,
                       time_block_bars=t.time_block_bars, day_weights=t.day_weights, lr=lr)


@torch.no_grad()
def predict_stage(trainer: Trainer, dataset: dict, idx: np.ndarray, x: torch.Tensor, ident: RunIdentity,
                  device: torch.device, *, stage: str, train_end, chunk: int, fold: int = 0) -> pd.DataFrame:
    """PredictionTable of the rows ``idx`` (inputs ``x``, aligned), in device-sized chunks; ``fold`` is the rolling
    fold written into the table (0 for a single split)."""
    parts = []
    cuts = (group_chunks(row_groups(x), chunk) if trainer.group_channel
            else [slice(s, s + chunk) for s in range(0, len(idx), chunk)])
    full = table_meta(dataset, idx, stage=stage, fold=fold, train_end=train_end)   # once; each chunk slices it
    for c in cuts:
        meta = {k: v[c] if isinstance(v, np.ndarray) else v for k, v in full.items()}
        groups = row_groups(x[c]) if trainer.group_channel else None   # whole timestamps per batch (C-01)
        parts.append(predict_table(trainer.model, x[c].to(device), meta, ident, groups=groups))
    return pd.concat(parts, ignore_index=True)


def epoch_line(row: dict, epochs: int) -> str:
    """One progress line per finished epoch for the Colab output."""
    def f(key):
        v = row.get(key)
        return "-" if v is None else f"{v:.4f}"
    secs = row.get("trace_epoch_seconds")
    return (f"epoch {row['epoch']}/{epochs}  train_loss {f('train_total_loss')}  val_loss {f('val_total_loss')}  "
            f"val_selection {f('val_selection_metric')}  lr {row['lr']:.2e}"
            + ("" if secs is None else f"  {secs:.0f}s"))
