"""Modular model trunk objectives

PURPOSE: The trunk's own loss (owner O-9): `difficulty` adds a head on h that predicts log(|label - ridge| + eps),
    ridge = a model-free closed-form fit of the label on the scaled window, fitted on TRAIN rows; `none` adds nothing.
TAGS: trunk objective, sample difficulty, ridge, residual, auxiliary head, fit from rows, train fitted, modular model
PITFALLS: the ridge is fitted by scalers.fit_scalers (TRAIN rows, after the input scalers; `fit_from_rows`) and
    raises on its first forward if unfitted; its coefficients are buffers (no gradient, saved in the state_dict) and
    its prediction is output detached; the head's gradient DOES reach the trunk (that is its point): a trunk trained
    mostly by difficulty learns volatility and may crowd out the weak direction signal (plan 3.2), so judge the arm
    on the mean head. The target of the loss is built in trainer/tasks.py (difficulty_task_loss) from the label and
    the ridge output, not here.
"""

import torch
from torch import nn

from nig_timenet_torch.core.schema import reg_label_key
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.registry import TRUNK_OBJECTIVES
from nig_timenet_torch.model.modular.settings import TrunkObjectiveSettings

__all__ = ["DifficultyObjective", "RidgeBaseline"]


class RidgeBaseline(nn.Module):
    """``intercept + flatten(scaled x) @ coef``: closed-form ridge buffers (NaN until ``fit`` or a state_dict)."""

    def __init__(self, seq_len: int, n_features: int, l2: float, input_scaler: nn.Module | None):
        super().__init__()
        self.l2, self.shape = float(l2), (seq_len, n_features)
        self._scaler = [input_scaler]       # a reference, not a child: the stem owns (and the state_dict holds) it
        self.register_buffer("coef", torch.full((seq_len * n_features,), float("nan")))
        self.register_buffer("intercept", torch.tensor(float("nan")))
        self._checked = False

    def _flat(self, x: torch.Tensor) -> torch.Tensor:
        scaler = self._scaler[0]
        return (x if scaler is None else scaler(x)).reshape(x.shape[0], -1)

    @torch.no_grad()
    def fit(self, x: torch.Tensor, y: torch.Tensor, chunk: int = 50_000) -> dict:
        """Closed-form ridge of ``y`` (N,) on the scaled flattened ``x`` (N, T, F) (float64 solve; the intercept is not
        penalised); returns the state for the run record."""
        if tuple(x.shape[1:]) != self.shape or x.shape[0] != y.shape[0] or x.shape[0] < 2:
            raise ValueError(f"RidgeBaseline.fit expects x (N >= 2, {self.shape[0]}, {self.shape[1]}) and y (N,), got "
                             f"{tuple(x.shape)} and {tuple(y.shape)}")
        d = self.coef.numel()
        n, sx, sy = 0, torch.zeros(d, dtype=torch.float64), 0.0
        xtx, xty = torch.zeros(d, d, dtype=torch.float64), torch.zeros(d, dtype=torch.float64)
        for i in range(0, x.shape[0], chunk):
            a = self._flat(x[i:i + chunk].to(self.coef.device)).to(torch.float64).cpu()   # the model's device
            b = y[i:i + chunk].to(torch.float64).cpu()
            n, sx, sy = n + a.shape[0], sx + a.sum(0), sy + float(b.sum())
            xtx += a.T @ a
            xty += a.T @ b
        mx, my = sx / n, sy / n
        cov = xtx - n * torch.outer(mx, mx) + self.l2 * torch.eye(d, dtype=torch.float64)
        coef = torch.linalg.solve(cov, xty - n * mx * my)
        intercept = my - float(mx @ coef)
        self.coef.copy_(coef.to(self.coef))
        self.intercept.fill_(intercept)
        self._checked = False
        return {"rows": int(n), "l2": self.l2, "intercept": intercept, "coef_norm": float(coef.norm())}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._checked and not torch.compiler.is_compiling():   # a compiled graph holds no host check
            if not bool(torch.isfinite(self.coef).all() and torch.isfinite(self.intercept)):
                raise RuntimeError("the trunk objective's ridge is not fitted: call model.scalers.fit_scalers(model, "
                                   "x_train, y_train) (run.build does) or load a state_dict that holds it")
            self._checked = True
        return self._flat(x) @ self.coef + self.intercept


class DifficultyObjective(nn.Module):
    """(x, h) -> {pred: predicted log difficulty (B, 1), ridge: the ridge prediction (B, 1), detached}; (B, 1)
    like every output of the contract (docs/model_plugin_howto.md)."""

    def __init__(self, s: TrunkObjectiveSettings, seq_len: int, n_features: int, d_h: int,
                 input_scaler: nn.Module | None, head_kind: str):
        super().__init__()
        self.target = s.target
        self.label_key = reg_label_key(s.target)
        self.keys = head_spec(head_kind, s.target).output_keys
        self.ridge = RidgeBaseline(seq_len, n_features, s.ridge_l2, input_scaler)
        self.head = nn.Sequential(nn.Linear(d_h, s.width), nn.GELU(), nn.Linear(s.width, 1))

    def fit_from_rows(self, x_train, y_train: dict) -> dict:
        """Called by scalers.fit_scalers on the TRAIN rows: the ridge of the target's regression label."""
        return self.ridge.fit(x_train, torch.as_tensor(y_train[self.label_key]))

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            ridge = self.ridge(x)
        return {self.keys["pred"]: self.head(h), self.keys["ridge"]: ridge.unsqueeze(-1)}


def _none(s, seq_len, n_features, d_h, input_scaler):
    return None


def _difficulty(s, seq_len, n_features, d_h, input_scaler):
    return DifficultyObjective(s, seq_len, n_features, d_h, input_scaler, "difficulty")


TRUNK_OBJECTIVES.register("none", _none, version=1, doc="no objective of the trunk's own (the default)",
                          head_kind=None)
TRUNK_OBJECTIVES.register("difficulty", _difficulty, version=1, head_kind="difficulty",
                          doc="a head on h predicts log(|label - train-fitted ridge| + eps), gradient into the trunk")
