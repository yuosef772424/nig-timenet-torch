"""Modular model heads

PURPOSE: The heads of the modular model: MeanHead (ordered means), EvidenceHead per target (nu, alpha, beta),
    ConfidenceHead2, ClassHead; Heads assembles the HEAD_REGISTRY-named output dict from the tower outputs.
TAGS: heads, nig, evidence head, mean head, confidence head, class head, label scale, output dict
PITFALLS: outputs are in label units (mu x s, beta x s^2, s fitted on TRAIN labels by scalers.fit_scalers, NaN until
    then: a forward before the fit raises); head_modules() returns the EvidenceHeads (nig_floor reads nu_min /
    alpha_min / beta_min and _s() from them); output names come only from model.heads (rule G1).
"""

import torch
import torch.nn.functional as F
from torch import nn

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.heads import class_outputs, head_spec, nig_outputs
from nig_timenet_torch.model.modular.settings import HeadSettings
from nig_timenet_torch.model.nig_layers import NIGUncertainty
from nig_timenet_torch.model.scalers import FittedScale

__all__ = ["MeanHead", "EvidenceHead", "ConfidenceHead2", "ClassHead", "Heads"]


class _LabelScaled(nn.Module):
    """``label_scale`` "train_std": a FittedScale buffer (set by scalers.fit_scalers); None: label units as they are."""

    def __init__(self, label_scale: str | None):
        super().__init__()
        self.fitted_scale = None if label_scale is None else FittedScale()

    def _s(self):
        """The scale as a 0-dim tensor (None = no scaling); same accessor NIGHead has (eval/nig_floor.py)."""
        return None if self.fitted_scale is None else self.fitted_scale()


class MeanHead(_LabelScaled):
    """Linear(z.mean -> n_targets) raw means in scaled units; ordered: high = close + softplus, low = close -
    softplus; times s."""

    def __init__(self, in_width: int, h: HeadSettings):
        super().__init__(h.label_scale)
        self.targets = tuple(h.targets)
        self.fc = nn.Linear(in_width, len(self.targets))
        self.ordered = bool(h.ordered_means) and set(self.targets) == set(TARGET_COLUMNS)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        mu = self.fc(z)
        col = {t: mu[:, i:i + 1] for i, t in enumerate(self.targets)}
        if self.ordered:
            close = col["close"]
            col = {"high": close + F.softplus(col["high"]), "close": close, "low": close - F.softplus(col["low"])}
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


class Heads(nn.Module):
    """forward(z_mean, z_uncertainty, z_confidence[, z_classification]) -> the output dict."""

    def __init__(self, widths: dict[str, int], h: HeadSettings):
        super().__init__()
        self.targets = tuple(h.targets)
        self.classification = bool(h.classification)
        self.mean = MeanHead(widths["mean"], h)
        self.evidence = nn.ModuleDict({t: EvidenceHead(widths["uncertainty"], h) for t in self.targets})
        self.confidence = nn.ModuleDict({t: ConfidenceHead2(widths["confidence"]) for t in self.targets})
        self.classes = nn.ModuleDict({t: ClassHead(widths["classification"]) for t in self.targets}
                                     if self.classification else {})
        self.unc = NIGUncertainty(h.unc_max)

    def output_names(self) -> list[str]:
        """Every key forward returns (HEAD_REGISTRY names)."""
        names = []
        for t in self.targets:
            spec = head_spec("nig_regression", t)
            names += [*spec.output_keys.values(), *spec.extra_output_keys.values()]
            if self.classification:
                names += list(head_spec("binary_classification", t).output_keys.values())
        return names

    def forward(self, z_mean, z_unc, z_conf, z_cls=None) -> dict[str, torch.Tensor]:
        mus = self.mean(z_mean)
        out: dict[str, torch.Tensor] = {}
        for t in self.targets:
            nu, alpha, beta = self.evidence[t](z_unc)
            epistemic, aleatoric = self.unc(nu, alpha, beta)
            out.update(nig_outputs(head_spec("nig_regression", t), mus[t], nu, alpha, beta, epistemic, aleatoric,
                                   self.confidence[t](z_conf, nu, alpha, beta)))
            if self.classification:
                out.update(class_outputs(head_spec("binary_classification", t), self.classes[t](z_cls)))
        return out
