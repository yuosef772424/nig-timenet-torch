"""Modular model stems

PURPOSE: Stems of the modular model: raw window (B, T, F) -> tokens (B, P, d_model): patch_linear or linear, an optional
    train-fitted InputScaler, cross input and a bin encoder (ple / slot).
TAGS: stem, patch embedding, input scaler, tokens, positional embedding, modular model, piecewise linear encoding,
    numerical embeddings, bins, quantiles
PITFALLS: the InputScaler is fitted by scalers.fit_scalers on TRAIN rows and raises on its first forward if unfitted;
    patch_linear pads the FRONT of the window with zeros (after scaling: the train mean) when the stride does not fit;
    ``cross_input`` "relative" reads the rows' timestamp group (Flow entry ``group``): the batch must hold whole
    timestamps (split.cross_section does), a row without peers gets zeros in the relative blocks. The BinEncoder's
    edges are fitted by scalers.fit_scalers (``fit_from_inputs``, after the InputScaler) on whole timestamps of the
    TRAIN rows and raise on the first forward if unfitted; ``x.tail`` (TailInput) is NOT encoded.
"""

import torch
from torch import nn
from torch.nn import functional as F

from nig_timenet_torch.model.cross_coin import CROSS_INPUTS
from nig_timenet_torch.model.modular.registry import STEMS
from nig_timenet_torch.model.modular.settings import StemSettings
from nig_timenet_torch.model.scalers import INPUT_SCALERS, WindowScaler

__all__ = ["PatchLinearStem", "LinearStem", "TailInput", "BinEncoder"]


def _input_scaler(s: StemSettings, n_features: int) -> nn.Module | None:
    factory = INPUT_SCALERS.get(s.input_scaler)
    return None if factory is None else factory(n_features)


_EXTRA_KINDS = {"window_std": "std", "window_rms": "rms"}     # StemSettings.input_extra -> WindowScaler kind


def _width(s: StemSettings, n_features: int) -> int:
    """Channels after the input extras (one copy of the window each) and the cross input (``relative`` multiplies
    them by its ``width_mult``)."""
    cls = CROSS_INPUTS[s.cross_input]
    return n_features * (1 + len(s.input_extra)) * (1 if cls is None else cls.width_mult)


def _token_width(s: StemSettings, n_features: int) -> int:
    """Channels the tokens are cut from: after the cross input and the bin encoder."""
    return _width(s, n_features) * (1 if s.encode == "none" else s.encode_bins)


class BinEncoder(nn.Module):
    """(B, T, C) -> (B, T, C * K): each channel over K bins whose edges are TRAIN quantiles (buffer ``edges``
    (C, K + 1), NaN until fitted). "ple": bin k holds 1 when the value is above it, (x - lo_k) / (hi_k - lo_k)
    inside it, 0 below (the first bin extends below, the last above: continuous; Gorishniy et al. 2022, "On
    Embeddings for Numerical Features in Tabular Deep Learning"). "slot": the value itself in its bin's slot, 0
    elsewhere."""

    def __init__(self, stem: "_Stem", channels: int, bins: int, mode: str):
        super().__init__()
        object.__setattr__(self, "_stem", stem)        # the owning stem (its scaler and cross input), for the fit
        self.mode, self.bins = mode, bins
        self.register_buffer("edges", torch.full((channels, bins + 1), float("nan")))
        self._checked = False

    @torch.no_grad()
    def fit_from_inputs(self, x_train: torch.Tensor, groups: torch.Tensor | None = None, rows: int = 8192) -> dict:
        """Quantile edges per channel from about ``rows`` TRAIN rows (whole timestamps when ``groups`` is given, so the
        cross input sees each timestamp's full cross-section), after the stem's scaler and cross input."""
        n = x_train.shape[0]
        step = max(1, n // rows)
        if groups is None:
            x, g = x_train[::step], None
        else:
            ids = torch.unique(groups.cpu())[::step]
            keep = torch.isin(groups.cpu(), ids)
            x, g = x_train[keep.to(x_train.device)], groups[keep.to(groups.device)]
        stem, dev = self.__dict__["_stem"], self.edges.device
        x = x.to(dev)
        x = stem.scale(x)
        if stem.cross_input is not None:
            x = stem.cross_input(x, None if g is None else g.to(dev))
        v = torch.sort(x.reshape(-1, x.shape[-1]).double().cpu(), dim=0).values
        q = torch.linspace(0, 1, self.bins + 1, dtype=torch.float64)
        edges = v[(q * (len(v) - 1)).round().long()].T.contiguous()            # (C, K + 1)
        self.edges.copy_(edges.to(self.edges))
        self._checked = False
        return {"rows": int(len(x)), "bins": self.bins, "mode": self.mode,
                "flat_bins": int((edges[:, 1:] - edges[:, :-1] <= 1e-9).sum())}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._checked and not torch.compiler.is_compiling():
            if not bool(torch.isfinite(self.edges).all()):
                raise RuntimeError("BinEncoder is not fitted: model.scalers.fit_scalers(model, x_train, y_train) sets "
                                   "its edges (run.build does) or load a state_dict that holds them")
            self._checked = True
        lo, hi = self.edges[:, :-1], self.edges[:, 1:]
        if self.mode == "ple":
            u = (x[..., None] - lo) / (hi - lo).clamp_min(1e-6)
            k = torch.arange(self.bins, device=x.device)
            u = torch.where(k > 0, u.clamp_min(0.0), u)                # the first bin extends below
            u = torch.where(k < self.bins - 1, u.clamp_max(1.0), u)    # the last bin extends above
        else:
            u = x.new_zeros(*x.shape, self.bins).scatter_(-1, self.slot_index(x)[..., None], x[..., None])
        return u.flatten(-2)

    def slot_index(self, x: torch.Tensor) -> torch.Tensor:
        """(..., C) -> (..., C) long: the slot of each value, 0 .. K - 1 = the inner edges strictly below it."""
        flat = x.reshape(-1, x.shape[-1]).T.contiguous()                         # (C, N)
        return torch.searchsorted(self.edges[:, 1:-1].contiguous(), flat).T.reshape(x.shape)


class _Stem(nn.Module):
    """Scaler (+ input extras beside it) -> cross input (optional) -> encoder (optional) -> tokenise -> Linear ->
    + learned positions -> dropout."""

    def __init__(self, s: StemSettings, n_features: int, n_tokens: int, token_width: int):
        super().__init__()
        self.input_scaler = _input_scaler(s, n_features)
        self.extras = nn.ModuleList(WindowScaler(n_features, _EXTRA_KINDS[k]) for k in s.input_extra)  # no state
        cls = CROSS_INPUTS[s.cross_input]
        self.cross_input = None if cls is None else cls()
        self.encoder = None if s.encode == "none" else BinEncoder(self, _width(s, n_features), s.encode_bins, s.encode)
        self.n_tokens = n_tokens
        self.embed = nn.Linear(token_width, s.d_model)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, s.d_model) * 0.02)
        self.drop = nn.Dropout(s.dropout)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def reads_group(self) -> bool:
        return self.cross_input is not None

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, F) -> (B, T, F * (1 + extras)): the scaler's output, then each input extra of the RAW window."""
        z = x if self.input_scaler is None else self.input_scaler(x)
        return torch.cat([z, *(e(x) for e in self.extras)], dim=-1) if len(self.extras) else z

    def forward(self, x: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        x = self.scale(x)
        if self.cross_input is not None:
            x = self.cross_input(x, group)
        if self.encoder is not None and self.encoder.mode == "slot":
            return self.drop(self._slot_embed(x) + self.pos)
        if self.encoder is not None:
            x = self.encoder(x)
        return self.drop(self.embed(self.tokens(x)) + self.pos)

    def _slot_embed(self, x: torch.Tensor) -> torch.Tensor:
        """``embed(tokens(encoder(x)))`` for the slot encoder without the dense (B, T, C * K) tensor: each value
        selects one column of ``embed.weight`` (its channel, slot and place in the patch) and scales it, a weighted
        embedding-bag sum. The same function of the same parameters (owner 2026-12-12: 1000 bins on the L4)."""
        enc, k = self.encoder, self.encoder.bins
        if not enc._checked and not torch.compiler.is_compiling():
            enc(x[:1, :1])                                                       # the fitted-edges check
        slot = enc.slot_index(x)
        length, stride, pad = getattr(self, "patch_len", 1), getattr(self, "stride", 1), getattr(self, "pad", 0)
        if pad:
            x, slot = F.pad(x, (0, 0, pad, 0)), F.pad(slot, (0, 0, pad, 0))
        xv = x.unfold(1, length, stride)                                         # (B, P, C, L)
        sv = slot.unfold(1, length, stride)
        c = torch.arange(x.shape[-1], device=x.device)[:, None]
        j = torch.arange(length, device=x.device)
        idx = (c * k + sv) * length + j                                          # the column of each value
        b, p = xv.shape[:2]
        out = F.embedding_bag(idx.reshape(b * p, -1), self.embed.weight.t(), mode="sum",
                              per_sample_weights=xv.reshape(b * p, -1).to(self.embed.weight.dtype))
        return (out + self.embed.bias).reshape(b, p, -1)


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
        x = stem.scale(x)
        if stem.cross_input is not None:
            x = stem.cross_input(x, group)
        return x[:, -self.bars:, :].reshape(len(x), -1)


class PatchLinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        length, stride = s.patch_len, s.patch_stride
        span = max(seq_len, length)
        pad = (length - span) % stride + (span - seq_len)   # front padding so that whole strides fit
        super().__init__(s, n_features, (seq_len + pad - length) // stride + 1, length * _token_width(s, n_features))
        self.patch_len, self.stride, self.pad = length, stride, pad

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 0, self.pad, 0))
        return x.unfold(1, self.patch_len, self.stride).flatten(2)   # (B, P, F * patch_len)


class LinearStem(_Stem):
    def __init__(self, s: StemSettings, n_features: int, seq_len: int):
        super().__init__(s, n_features, seq_len, _token_width(s, n_features))

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _patch_linear(s: StemSettings, n_features: int, seq_len: int) -> tuple[nn.Module, int]:
    return PatchLinearStem(s, n_features, seq_len), s.d_model


def _linear(s: StemSettings, n_features: int, seq_len: int) -> tuple[nn.Module, int]:
    return LinearStem(s, n_features, seq_len), s.d_model


STEMS.register("patch_linear", _patch_linear, version=1,
               doc="strided patches over time -> Linear + learned positions (the default)")
STEMS.register("linear", _linear, version=1, doc="one token per bar: Linear F -> d_model + learned positions")
