"""Output heads (source: crypto-signal-prediction model/heads.py @ aeafc564): HeadSpec, HEAD_REGISTRY and the
classification heads' forwards (BUILD_PLAN.md P14/P17).

PURPOSE:  The ONE head vocabulary: HEAD_REGISTRY (a head KIND -> output keys, label key, task type, output width,
          forward), head_spec, and the nig_outputs / class_outputs helpers that assemble a head's output dict.
TAGS:     heads, head registry, head spec, output keys, nig outputs, class outputs, task type, output width
PITFALLS: nig_regression is registered with no forward (the builder needs all three targets at once for OrderedMeans);
          a classification kind's forward returns PROBABILITIES under a key named ``..._class_logits``. Builders and
          architectures assemble output dicts ONLY through nig_outputs / class_outputs / aux_outputs (rule G1). The
          auxiliary kinds (side_payoff, upper_quantile; owner 2026-11-19) read the SAME label as the NIG head of
          their target; their outputs are in price-return (side_payoff) or log-return (upper_quantile) units. The
          `decision` kind (modular model only) outputs 3 raw logits (long, short, flat), width 3, no forward here.

One HEAD_REGISTRY entry per head KIND; its metadata are templates with ``{target}`` that ``head_spec(kind, target)``
fills into a HeadSpec — the single vocabulary linking a head's output keys, its label key and its loss task type
(section 1, C1). nig_regression is registered too, so the registry lists every kind the builder accepts. Metadata
``output_width``: width of a classification head's last Linear (1 = binary; None = the model's ``n_classes``).
"""

from dataclasses import dataclass

import torch
from torch import nn

from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.core.schema import CLASS_LABEL_KEY, REG_LABEL_KEY

__all__ = ["HeadSpec", "HEAD_REGISTRY", "head_spec", "classification_head_forward", "multiclass_head_forward",
           "kinds_with_task", "class_head_kind", "head_width", "nig_outputs", "class_outputs", "AUX_TASK_TYPES",
           "aux_head_forward", "aux_outputs"]


@dataclass(frozen=True)
class HeadSpec:
    name: str
    kind: str
    output_keys: dict[str, str]
    label_key: str
    task_type: str
    label_encoding: str
    default_weight: float
    eval_role: str
    extra_output_keys: dict[str, str]


HEAD_REGISTRY = Registry("head", Contract(
    "head", required_meta=("output_keys", "label_key", "task_type"),
    optional_meta=("head_name", "label_encoding", "default_weight", "eval_role", "extra_output_keys",
                                     "output_width")))


def head_spec(kind: str, target: str) -> HeadSpec:
    meta = HEAD_REGISTRY.entry(kind).meta
    return HeadSpec(name=meta.get("head_name", "{target}").format(target=target), kind=kind,
                    output_keys={role: k.format(target=target) for role, k in meta["output_keys"].items()},
                    label_key=meta["label_key"].format(target=target), task_type=meta["task_type"],
                    label_encoding=meta.get("label_encoding", ""),
                    default_weight=float(meta.get("default_weight", 1.0)), eval_role=meta.get("eval_role", ""),
                    extra_output_keys={role: k.format(target=target)
                                       for role, k in meta.get("extra_output_keys", {}).items()})


def kinds_with_task(kinds, task_type: str) -> list[str]:
    """The head kinds of ``kinds`` whose registered task type is ``task_type`` ("evidential" / "classification");
    an unregistered kind raises UnknownNameError."""
    return [k for k in kinds if HEAD_REGISTRY.entry(k).meta["task_type"] == task_type]


def class_head_kind(kinds, target: str) -> str | None:
    """The one classification kind of a target's head list (None if it has none). Two of them would share the
    Keras layer names ``class_fc_{target}``, so that raises."""
    found = kinds_with_task(kinds, "classification")
    if len(found) > 1:
        raise ValueError(f"{target!r}: {found} share the Keras layer names class_fc_{target}")
    return found[0] if found else None


def head_width(kind: str, n_classes: int) -> int:
    """Width of a classification head's last Linear: the registered ``output_width``, else ``n_classes``."""
    meta = HEAD_REGISTRY.entry(kind).meta
    if "output_width" not in meta:
        raise ValueError(f"head kind {kind!r} has no classification output width")
    width = meta["output_width"]
    return int(n_classes if width is None else width)


def nig_outputs(spec: HeadSpec, mu, nu, alpha, beta, epistemic, aleatoric, confidence) -> dict:
    """The output dict of one nig_regression head, keys from ``spec`` (head_spec("nig_regression", target))."""
    k, e = spec.output_keys, spec.extra_output_keys
    return {k["mu"]: mu, k["nu"]: nu, k["alpha"]: alpha, k["beta"]: beta, e["epistemic"]: epistemic,
            e["aleatoric"]: aleatoric, k["confidence"]: confidence}


def class_outputs(spec: HeadSpec, probabilities) -> dict:
    """The output dict of one classification head: its probabilities under ``spec.output_keys["logits"]``."""
    return {spec.output_keys["logits"]: probabilities}


def classification_head_forward(x: torch.Tensor, fc: nn.Linear, out: nn.Linear,
                                drop: nn.Module | None = None) -> torch.Tensor:
    """Dense(relu) -> Dropout -> Dense(sigmoid). The output is a PROBABILITY although upstream names it
    ``y_{target}_class_logits``."""
    h = torch.relu(fc(x))
    if drop is not None:
        h = drop(h)
    return torch.sigmoid(out(h))


def multiclass_head_forward(x: torch.Tensor, fc: nn.Linear, out: nn.Linear,
                            drop: nn.Module | None = None) -> torch.Tensor:
    """Dense(relu) -> Dropout -> Dense(n_classes, softmax): class PROBABILITIES under the name
    ``y_{target}_class_logits`` (upstream convention; the loss uses from_logits=False)."""
    h = torch.relu(fc(x))
    if drop is not None:
        h = drop(h)
    return torch.softmax(out(h), dim=-1)


def aux_head_forward(x: torch.Tensor, fc: nn.Linear, out: nn.Linear,
                     drop: nn.Module | None = None) -> torch.Tensor:
    """Dense(relu) -> Dropout -> Dense(width, linear): an auxiliary head's raw values (B, width)."""
    h = torch.relu(fc(x))
    if drop is not None:
        h = drop(h)
    return out(h)


def aux_outputs(spec: HeadSpec, values: torch.Tensor) -> dict:
    """The output dict of one auxiliary head: column i of ``values`` (B, width) under the i-th output key."""
    return {key: values[:, i] for i, key in enumerate(spec.output_keys.values())}


#: task types of the auxiliary heads (they read the label of their target's NIG head; model.builder ``aux_heads``)
AUX_TASK_TYPES = ("side_payoff", "pinball", "difficulty")

HEAD_REGISTRY.register(
    "nig_regression", None, version=1, head_name="{target}_reg",
    output_keys={"mu": "y_{target}", "nu": "y_{target}_nu", "alpha": "y_{target}_alpha", "beta": "y_{target}_beta",
                 "confidence": "y_{target}_confidence"},
    label_key=REG_LABEL_KEY, task_type="evidential", label_encoding="continuous", default_weight=1.0,
    eval_role="price",
    # model outputs of this head kind that no loss reads (so not in output_keys); used by model.contract (P31)
    extra_output_keys={"epistemic": "y_{target}_epistemic", "aleatoric": "y_{target}_aleatoric"})
HEAD_REGISTRY.register(
    "binary_classification", classification_head_forward, version=1, head_name="{target}_class",
    output_keys={"logits": "y_{target}_class_logits"}, label_key=CLASS_LABEL_KEY, task_type="classification",
    label_encoding="binary", default_weight=1.0, eval_role="direction", output_width=1)
HEAD_REGISTRY.register(
    "multiclass_classification", multiclass_head_forward, version=1, head_name="{target}_class",
    output_keys={"logits": "y_{target}_class_logits"}, label_key=CLASS_LABEL_KEY, task_type="classification",
    label_encoding="multiclass", default_weight=1.0, eval_role="direction", output_width=None)
# owner 2026-11-19 (LS1): one head per trade side, each regressed on what that side is PAID after cost (long
# e^y - 1 - c, short 1 - e^y - c, y = the log-return label): the short's exp() cost stays inside its own head
HEAD_REGISTRY.register(
    "side_payoff", aux_head_forward, version=1, head_name="{target}_side",
    output_keys={"long": "y_{target}_long_payoff", "short": "y_{target}_short_payoff"},
    label_key=REG_LABEL_KEY, task_type="side_payoff", label_encoding="continuous", default_weight=1.0,
    eval_role="side", output_width=2)
# owner 2026-11-19 (LS1): an upper quantile of the log-return label (pinball loss), for a "no short into a likely
# squeeze" rule; a quantile of log(1 + r) is the same quantile of r, so no exp() correction is needed
HEAD_REGISTRY.register(
    "upper_quantile", aux_head_forward, version=1, head_name="{target}_upq",
    output_keys={"q": "y_{target}_upper_q"}, label_key=REG_LABEL_KEY, task_type="pinball",
    label_encoding="continuous", default_weight=1.0, eval_role="tail", output_width=1)
# owner 2026-12-06 (O-9): the trunk's own objective of the modular model: a head on h predicts how hard the row is,
# log(|label - ridge| + eps); it outputs that prediction and the (detached) ridge baseline the loss builds its target
# from. No forward here: model/modular/objectives.py builds it (the old builder's aux heads refuse it).
HEAD_REGISTRY.register(
    "difficulty", None, version=1, head_name="{target}_difficulty",
    output_keys={"pred": "y_{target}_difficulty", "ridge": "y_{target}_ridge"},
    label_key=REG_LABEL_KEY, task_type="difficulty", label_encoding="continuous", default_weight=1.0,
    eval_role="trunk")
# owner 2026-12-06 (plan 3.2): the modular model's decision head: 3 raw logits per row, columns (long, short, flat),
# from its own tower; it never touches mu. No forward here: model/modular/head_parts.py builds it; it is a model
# option (heads.decision), not an entry of a target's head list, so only the close target names it.
HEAD_REGISTRY.register(
    "decision", None, version=1, head_name="{target}_decision",
    output_keys={"logits": "y_{target}_decision_logits"},
    # model wta.n_experts > 0 (model/modular/wta.py): the real experts' logits (B, K, 3), the gate (B, K [+ 1]) and
    # the noise expert's logits (B, 3); "logits" is then their gate-weighted mixture
    extra_output_keys={"expert_logits": "y_{target}_decision_expert_logits",
                       "gate_logits": "y_{target}_decision_gate_logits",
                       "noise_logits": "y_{target}_decision_noise_logits"},
    label_key=REG_LABEL_KEY, task_type="decision", label_encoding="continuous", default_weight=1.0,
    eval_role="decision", output_width=3)
