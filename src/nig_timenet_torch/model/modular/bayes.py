"""Modular model Bayesian layer

PURPOSE: BayesLinear, a linear layer with a mean-field Gaussian posterior on its weights (Bayes by Backprop with the
    local reparameterisation trick), its closed-form KL and an exact Gaussian predictive; the bayes_mlp tower body.
TAGS: bayesian, bayes linear, variational, kl divergence, local reparameterisation, predictive variance, epistemic
PITFALLS: the KL enters the loss ONLY through extra_loss() = KL / n_train (the KL per training row, ELBO per row), and
    n_train is set by scalers.fit_scalers (fit_from_rows, TRAIN rows; NaN until then: extra_loss raises in training);
    training forward samples (one eps per row and output), eval forward is deterministic and predictive(z) is the
    exact (mean, var) of the layer's output under the posterior (no sampling); no MC dropout (owner decision
    2026-12-06). The prior is N(0, prior_sd^2) on every weight and bias; init_sd is small so training starts near a
    plain linear layer.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from nig_timenet_torch.model.modular.settings import BayesSettings

__all__ = ["BayesLinear", "bayes_mlp_body"]


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class BayesLinear(nn.Module):
    """y = z W^T + b with W, b ~ N(m, softplus(rho)^2) independently; prior N(0, prior_sd^2)."""

    def __init__(self, in_features: int, out_features: int, prior_sd: float = 1.0, init_sd: float = 1e-3):
        super().__init__()
        self.prior_sd = float(prior_sd)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))   # nn.Linear's initialisation
        nn.init.uniform_(self.bias, -bound, bound)
        rho = _inv_softplus(init_sd)
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), rho))
        self.bias_rho = nn.Parameter(torch.full((out_features,), rho))
        self.register_buffer("n_train", torch.tensor(float("nan")))

    def sds(self) -> tuple[torch.Tensor, torch.Tensor]:
        return F.softplus(self.weight_rho), F.softplus(self.bias_rho)

    def kl(self) -> torch.Tensor:
        """KL(q || p) summed over every weight and bias: log(P / sd) + (sd^2 + m^2) / (2 P^2) - 1/2."""
        p = self.prior_sd
        total = torch.zeros((), dtype=torch.float32, device=self.weight.device)
        for m, sd in zip((self.weight, self.bias), self.sds(), strict=True):
            total = total + (math.log(p) - torch.log(sd) + (sd.square() + m.square()) / (2 * p * p) - 0.5).sum()
        return total

    @torch.no_grad()
    def fit_from_rows(self, x_train, y_train: dict) -> dict:
        """Set n_train to the number of TRAIN rows (scalers.fit_scalers calls this after the input scalers)."""
        self.n_train.fill_(float(x_train.shape[0]))
        return {"n_train": int(x_train.shape[0])}

    def extra_loss(self) -> torch.Tensor | None:
        """KL / n_train in training mode, None in eval."""
        if not self.training:
            return None
        if not torch.compiler.is_compiling() and not bool(torch.isfinite(self.n_train)):
            raise RuntimeError("BayesLinear.n_train is not set: model.scalers.fit_scalers(model, x_train, "
                               "y_train) sets it (run.build does) or load a state_dict that holds it")
        return self.kl() / self.n_train

    def predictive(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact (mean, variance) of the output under independent Gaussian weights and bias: mean = z m^T + m_b,
        var = z^2 sd^2^T + sd_b^2."""
        sd_w, sd_b = self.sds()
        return F.linear(z, self.weight, self.bias), F.linear(z.square(), sd_w.square(), sd_b.square())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mean, var = self.predictive(z)
        if not self.training:
            return mean
        return mean + var.sqrt() * torch.randn_like(mean)   # local reparameterisation: one eps per row and output


def bayes_mlp_body(depth: int, width: int, dropout: float, in_width: int, b: BayesSettings) -> nn.Sequential:
    """depth x (BayesLinear, GELU, Dropout)."""
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers += [BayesLinear(in_width, width, b.prior_sd, b.init_sd), nn.GELU(), nn.Dropout(dropout)]
        in_width = width
    return nn.Sequential(*layers)
