"""Modular model heads

PURPOSE: The heads of the modular model: MeanHead (optional ordered means), EvidenceHead, ConfidenceHead2, ClassHead,
    DecisionHead (3 logits); Heads builds the HEAD_REGISTRY-named output dict, shared or one set per target.
TAGS: heads, nig, evidence head, mean head, confidence head, class head, decision head, per target, output dict
PITFALLS: per_target: Heads.mean is a ModuleDict of one-column MeanHeads (each its own last layer and FittedScale)
    and forward takes the towers' outputs group by group (mean, uncertainty, confidence, classification), each group
    one tensor per target in heads.targets order; shared: one tensor per group. DecisionHead emits raw logits
    (B, 3) in the order (long, short, flat), not probabilities. Outputs are in label units (mu x s, beta x s^2, s
    fitted on TRAIN labels by scalers.fit_scalers, NaN until then: a forward before the fit raises);
    head_modules() returns the EvidenceHeads (nig_floor reads nu_min /
    alpha_min / beta_min and _s() from them); output names come only from model.heads (rule G1).
    mean_layer "bayes": in EVAL the epistemic output is s * sd of the mean layer's exact predictive, replacing the NIG
    one; with ordered means every target gets the CLOSE column's sd (the softplus offsets add no weight uncertainty of
    their own); in training the NIG epistemic is output (the loss does not read it: trainer/tasks.py derives its
    epistemic stat from nu / alpha / beta).
"""

import torch
import torch.nn.functional as F
from torch import nn

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.heads import class_outputs, head_spec, nig_outputs
from nig_timenet_torch.model.modular.bayes import BayesLinear
from nig_timenet_torch.model.modular.settings import BayesSettings, HeadSettings
from nig_timenet_torch.model.nig_layers import NIGUncertainty
from nig_timenet_torch.model.scalers import FittedScale

__all__ = ["MeanHead", "EvidenceHead", "ConfidenceHead2", "ClassHead", "DecisionHead", "Heads", "DECISION_ORDER"]

#: the decision head's logit columns
DECISION_ORDER = ("long", "short", "flat")


class _LabelScaled(nn.Module):
    """``label_scale`` "train_std": a FittedScale buffer (set by scalers.fit_scalers); None: label units as they are."""

    def __init__(self, label_scale: str | None):
        super().__init__()
        self.fitted_scale = None if label_scale is None else FittedScale()

    def _s(self):
        """The scale as a 0-dim tensor (None = no scaling); same accessor NIGHead has (eval/nig_floor.py)."""
        return None if self.fitted_scale is None else self.fitted_scale()


#: the mean head's last layer by name (settings.MEAN_LAYERS)
MEAN_LAYER_BUILDERS = {"linear": lambda i, o, b: nn.Linear(i, o),
                       "bayes": lambda i, o, b: BayesLinear(i, o, b.prior_sd, b.init_sd)}



def _zero_layer(fc: nn.Module) -> None:
    """Neutral start: weights and bias 0, so mu = 0 on every row (no side favoured by the seed); the layer's own
    gradient (z x the error) is not 0, so it learns from the first step."""
    nn.init.zeros_(fc.weight)
    nn.init.zeros_(fc.bias)


#: the mean head's last layer at the start, by name (settings.MEAN_INITS)
MEAN_INIT_FNS = {"torch": lambda fc: None, "zero": _zero_layer}


def _label_unit(mu, s, nu, alpha, beta, unc):
    """Today's model: the mean as the mean head gives it (s x fc(z))."""
    return mu


def _own_sd_unit(mu, s, nu, alpha, beta, unc):
    """fc(z) x the row's own NIG predictive sd (aleatoric and epistemic), detached: the uncertainty branch sets the
    unit, the mean's loss never moves it."""
    epistemic, aleatoric = unc(nu, alpha, beta)
    sd = torch.sqrt(epistemic.square() + aleatoric.square()).detach()
    return (mu if s is None else mu / s) * sd


#: the unit of the mean head's output, by name (settings.MEAN_SCALES)
MEAN_SCALE_FNS = {"label": _label_unit, "own_sd": _own_sd_unit}


class MeanHead(_LabelScaled):
    """Linear(z.mean -> n_targets) raw means in scaled units; ordered: high = close + softplus, low = close -
    softplus; times s."""

    def __init__(self, in_width: int, h: HeadSettings, bayes: BayesSettings, targets: tuple[str, ...] | None = None):
        super().__init__(h.label_scale)
        self.targets = tuple(h.targets if targets is None else targets)
        self.fc = MEAN_LAYER_BUILDERS[h.mean_layer](in_width, len(self.targets), bayes)
        MEAN_INIT_FNS[h.mean_init](self.fc)
        self.ordered = bool(h.ordered_means) and set(self.targets) == set(TARGET_COLUMNS)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        mu = self.fc(z)
        col = {t: mu[:, i:i + 1] for i, t in enumerate(self.targets)}
        if self.ordered:
            close = col["close"]
            col = {"high": close + F.softplus(col["high"]), "close": close, "low": close - F.softplus(col["low"])}
        s = self._s()
        return col if s is None else {t: s * v for t, v in col.items()}

    def epistemic(self, z: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """Per target the sd of the mean under the layer's posterior, in label units (exact predictive, no sampling);
        None when the last layer is a plain Linear. With ordered means every target gets the close column's sd."""
        if not isinstance(self.fc, BayesLinear):
            return None
        sd = self.fc.predictive(z)[1].sqrt()
        col = {t: sd[:, i:i + 1] for i, t in enumerate(self.targets)}
        if self.ordered:
            col = dict.fromkeys(self.targets, col["close"])
        s = self._s()
        return col if s is None else {t: s * v for t, v in col.items()}


class EvidenceHead(_LabelScaled):
    """Linear(z.uncertainty -> 3) -> nu = softplus + nu_min, alpha = softplus + alpha_min,
    beta = (softplus + beta_min) * s^2 (nu, alpha are unit-free)."""

    def __init__(self, in_width: int, h: HeadSettings):
        super().__init__(h.label_scale)
        self.nu_min, self.alpha_min, self.beta_min = h.nu_min, h.alpha_min, h.beta_min
        self.fc = nn.Linear(in_width, 3)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.fc(z)
        nu = F.softplus(p[:, 0:1]) + self.nu_min
        alpha = F.softplus(p[:, 1:2]) + self.alpha_min
        beta = F.softplus(p[:, 2:3]) + self.beta_min
        s = self._s()
        return nu, alpha, (beta if s is None else (s * s) * beta)


class ConfidenceHead2(nn.Module):
    """0.05 + 0.93 * sigmoid(Linear([z.confidence, detached log nu, log(alpha - 1), log beta]))."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width + 3, 1)

    def forward(self, z: torch.Tensor, nu, alpha, beta) -> torch.Tensor:
        u = torch.cat([torch.log(nu), torch.log(alpha - 1.0), torch.log(beta)], dim=-1).detach()
        return 0.05 + 0.93 * torch.sigmoid(self.fc(torch.cat([z, u], dim=-1)))


class ClassHead(nn.Module):
    """Linear(z.classification -> 1) -> sigmoid probability of the up class."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(z))


class DecisionHead(nn.Module):
    """Linear(z.decision -> 3): raw logits for the actions (long, short, flat), ``DECISION_ORDER``."""

    def __init__(self, in_width: int):
        super().__init__()
        self.fc = nn.Linear(in_width, len(DECISION_ORDER))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class Heads(nn.Module):
    """shared: forward(z_mean, z_uncertainty, z_confidence[, z_classification]) -> the output dict. per_target:
    the same groups, each group's tensors one per target (heads.targets order), flattened into the call."""

    def __init__(self, widths: dict[str, int], h: HeadSettings, bayes: BayesSettings, per_target: bool = False):
        super().__init__()
        self.targets = tuple(h.targets)
        self.classification = bool(h.classification)
        self.per_target = bool(per_target)
        self.mean = (nn.ModuleDict({t: MeanHead(widths["mean"], h, bayes, (t,)) for t in self.targets})
                     if per_target else MeanHead(widths["mean"], h, bayes))
        self.evidence = nn.ModuleDict({t: EvidenceHead(widths["uncertainty"], h) for t in self.targets})
        self.confidence = nn.ModuleDict({t: ConfidenceHead2(widths["confidence"]) for t in self.targets})
        self.classes = nn.ModuleDict({t: ClassHead(widths["classification"]) for t in self.targets}
                                     if self.classification else {})
        self.unc = NIGUncertainty(h.unc_max)
        self.mean_unit = MEAN_SCALE_FNS[h.mean_scale]

    def output_names(self) -> list[str]:
        """Every key forward returns (HEAD_REGISTRY names)."""
        names = []
        for t in self.targets:
            spec = head_spec("nig_regression", t)
            names += [*spec.output_keys.values(), *spec.extra_output_keys.values()]
            if self.classification:
                names += list(head_spec("binary_classification", t).output_keys.values())
        return names

    def _split(self, zs: tuple) -> list[dict[str, torch.Tensor]]:
        """The call's tensors as one {target: z} per group (shared: every target reads the group's one tensor)."""
        if not self.per_target:
            return [dict.fromkeys(self.targets, z) for z in zs]
        n = len(self.targets)
        return [dict(zip(self.targets, zs[i:i + n], strict=True)) for i in range(0, len(zs), n)]

    def forward(self, *zs: torch.Tensor) -> dict[str, torch.Tensor]:
        groups = self._split(zs)
        z_mean, z_unc, z_conf = groups[:3]
        z_cls = groups[3] if self.classification else None
        if self.per_target:
            mus = {t: self.mean[t](z_mean[t])[t] for t in self.targets}
            sds = None if self.training else {t: self.mean[t].epistemic(z_mean[t]) for t in self.targets}
            sds = None if sds is None or any(v is None for v in sds.values()) else {t: v[t] for t, v in sds.items()}
        else:
            z = z_mean[self.targets[0]]
            mus = self.mean(z)
            sds = None if self.training else self.mean.epistemic(z)   # Bayesian mean layer: eval epistemic
        out: dict[str, torch.Tensor] = {}
        for t in self.targets:
            nu, alpha, beta = self.evidence[t](z_unc[t])
            s = (self.mean[t] if self.per_target else self.mean)._s()
            mus[t] = self.mean_unit(mus[t], s, nu, alpha, beta, self.unc)
            epistemic, aleatoric = self.unc(nu, alpha, beta)
            epistemic = epistemic if sds is None else sds[t]
            out.update(nig_outputs(head_spec("nig_regression", t), mus[t], nu, alpha, beta, epistemic, aleatoric,
                                   self.confidence[t](z_conf[t], nu, alpha, beta)))
            if self.classification:
                out.update(class_outputs(head_spec("binary_classification", t), self.classes[t](z_cls[t])))
        return out
