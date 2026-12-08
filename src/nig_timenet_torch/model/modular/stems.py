"""Modular model stems

PURPOSE: Stems of the modular model: raw window (B, T, F) -> tokens (B, P, d_model); patch_linear (strided patches)
    and linear (one token per bar), both behind an optional train-fitted InputScaler.
TAGS: stem, patch embedding, input scaler, tokens, positional embedding, modular model
PITFALLS: the InputScaler is fitted by scalers.fit_scalers on TRAIN rows and raises on its first forward if unfitted;
    patch_linear pads the FRONT of the window with zeros (after scaling: the train mean) when the stride does not fit;
    ``cross_input`` "relative" reads the rows' timestamp group (Flow entry ``group``): the batch must hold whole
    timestamps (split.cross_section does), a row without peers gets zeros in the relative blocks.
"""

import torch
from torch import nn
from torch.nn import functional as F

from nig_timenet_torch.model.cross_coin import CROSS_INPUTS
from nig_timenet_torch.model.modular.registry import STEMS
from nig_timenet_torch.model.modular.settings import StemSettings
from nig_timenet_torch.model.scalers import INPUT_SCALERS

__all__ = ["PatchLinearStem", "LinearStem", "TailInput"]


def _input_scaler(s: StemSettings, n_features: int) -> nn.Module | None:
    factory = INPUT_SCALERS.get(s.input_scaler)
    return None if factory is None else factory(n_features)


def _width(s: StemSettings, n_features: int) -> int:
    """Channels after the cross input (``relative`` multiplies them by its ``width_mult``)."""
    cls = CROSS_INPUTS[s.cross_input]
    return n_features * (1 if cls is None else cls.width_mult)


class _Stem(nn.Module):
    """Scaler -> cross input (optional) -> tokenise -> Linear -> + learned positions -> dropout."""

    def __init__(self, s: StemSettings, n_features: int, n_tokens: int, token_width: int):
        super().__init__()
        self.input_scaler = _input_scaler(s, n_features)
        cls = CROSS_INPUTS[s.cross_input]
        self.cross_input = None if cls is None else cls()
        self.n_tokens = n_tokens
        self.embed = nn.Linear(token_width, s.d_model)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, s.d_model) * 0.02)
        self.drop = nn.Dropout(s.dropout)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def reads_group(self) -> bool:
        return self.cross_input is not None

    def forward(self, x: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        if self.input_scaler is not None:
            x = self.input_scaler(x)
        if self.cross_input is not None:
            x = self.cross_input(x, group)
        return self.drop(self.embed(self.tokens(x)) + self.pos)


class TailInput(nn.Module):
    """x (B, T, F) [, group] -> (B, bars * channels): the last ``bars`` bars after the stem's own scaler and cross
    input. No parameters; the stem is held unregistered, so its scaler is fitted, moved and saved once (by the stem)."""

    def __init__(self, stem: _Stem, bars: int, n_features: int, s: StemSettings):
        super().__init__()
        self.__dict__["_stem"] = stem
        self.bars = bars
        self.width = bars * _width(s, n_features)

    def forward(self, x: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        stem = self.__dict__["_stem"]
        if stem.input_scaler is not None:
            x = stem.input_scaler(x)
        if stem.cross_input is not None:
            x = stem.cross_input(x, group)
        return x[:, -self.bars:, :].reshape(len(x), -1)


class PatchLinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        length, stride = s.patch_len, s.patch_stride
        span = max(seq_len, length)
        pad = (length - span) % stride + (span - seq_len)   # front padding so that whole strides fit
        super().__init__(s, n_features, (seq_len + pad - length) // stride + 1, length * _width(s, n_features))
        self.patch_len, self.stride, self.pad = length, stride, pad

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 0, self.pad, 0))
        return x.unfold(1, self.patch_len, self.stride).flatten(2)   # (B, P, F * patch_len)


class LinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        super().__init__(s, n_features, seq_len, _width(s, n_features))

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _patch_linear(s: StemSettings, n_features: int, seq_len: int) -> tuple[nn.Module, int]:
    return PatchLinearStem(s, n_features, seq_len), s.d_model


def _linear(s: StemSettings, n_features: int, seq_len: int) -> tuple[nn.Module, int]:
    return LinearStem(s, n_features, seq_len), s.d_model


STEMS.register("patch_linear", _patch_linear, version=1,
               doc="strided patches over time -> Linear + learned positions (the default)")
STEMS.register("linear", _linear, version=1, doc="one token per bar: Linear F -> d_model + learned positions")
