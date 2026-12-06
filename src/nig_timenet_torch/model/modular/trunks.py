"""Modular model trunks

PURPOSE: Trunks of the modular model: tokens (B, P, d) -> h (B, d); transformer (pre-norm encoder layers), gru and
    mlp (flatten); the sequence trunks read out concat(last token, mean token) through Linear + GELU.
TAGS: trunk, transformer, gru, mlp, readout, tokens, modular model
PITFALLS: n_heads must divide d_model (transformer); the stem's tokens stay in the Flow, only `h` is written; the
    mlp trunk is tied to the number of tokens (the window length), the others are not.
"""

import torch
from torch import nn

from nig_timenet_torch.model.modular.registry import TRUNKS
from nig_timenet_torch.model.modular.settings import TrunkSettings

__all__ = ["SequenceTrunk", "MlpTrunk"]


class SequenceTrunk(nn.Module):
    """encode(tokens) -> LayerNorm -> readout concat(last, mean) -> Linear(2d -> d) -> GELU."""

    def __init__(self, encoder: nn.Module, d_model: int):
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.encoder(tokens))
        return self.readout(torch.cat([z[:, -1], z.mean(dim=1)], dim=-1))


class _Blocks(nn.Module):
    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        if d_model % s.n_heads:
            raise ValueError(f"transformer trunk: n_heads {s.n_heads} must divide d_model {d_model}")
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model, s.n_heads, dim_feedforward=s.ffn_mult * d_model, dropout=s.dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(s.n_layers))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens)
        return tokens


class _Gru(nn.Module):
    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, num_layers=s.n_layers, batch_first=True,
                          dropout=s.dropout if s.n_layers > 1 else 0.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.gru(tokens)[0]


class MlpTrunk(nn.Sequential):
    def __init__(self, s: TrunkSettings, d_model: int, n_tokens: int):
        layers: list[nn.Module] = [nn.Flatten()]
        width = n_tokens * d_model
        for _ in range(s.n_layers):
            layers += [nn.Linear(width, d_model), nn.GELU(), nn.Dropout(s.dropout)]
            width = d_model
        super().__init__(*layers)


def _transformer(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    return SequenceTrunk(_Blocks(s, d_model), d_model), d_model


def _gru(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    return SequenceTrunk(_Gru(s, d_model), d_model), d_model


def _mlp(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    return MlpTrunk(s, d_model, n_tokens), d_model


TRUNKS.register("transformer", _transformer, version=1, doc="n_layers pre-norm encoder blocks, GELU, last+mean readout")
TRUNKS.register("gru", _gru, version=1, doc="n_layers GRU over the tokens, last+mean readout")
TRUNKS.register("mlp", _mlp, version=1, doc="flatten the tokens, n_layers x (Linear, GELU, Dropout)")
