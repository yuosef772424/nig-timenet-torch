"""Modular model trunks

PURPOSE: Trunks of the modular model: tokens (B, P, d) -> h (B, d); transformer (pre-norm encoder layers), gru and
    mlp (flatten); the sequence trunks read out concat(last token, mean token) through Linear + GELU, or (readout
    "last") the last token alone; ``causal`` masks the transformer's attention to earlier tokens.
TAGS: trunk, transformer, gru, mlp, readout, tokens, modular model
PITFALLS: n_heads must divide d_model (transformer); the stem's tokens stay in the Flow, only `h` is written; the
    mlp trunk is tied to the number of tokens (the window length), the others are not.
"""

import torch
from torch import nn

from nig_timenet_torch.model.modular.registry import TRUNKS
from nig_timenet_torch.model.modular.settings import TRUNK_READOUTS, TrunkSettings

__all__ = ["SequenceTrunk", "MlpTrunk"]


class SequenceTrunk(nn.Module):
    """encode(tokens) -> LayerNorm -> readout: "last_mean" = concat(last, mean) -> Linear(2d -> d) -> GELU (today);
    "last" = the last token as it is (no layer: only the last cell reaches the outputs)."""

    def __init__(self, encoder: nn.Module, d_model: int, readout: str = TRUNK_READOUTS[0]):
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(d_model)
        self.last_only = readout != TRUNK_READOUTS[0]
        if not self.last_only:
            self.readout = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.encoder(tokens))
        if self.last_only:
            return z[:, -1]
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
        self.causal = s.causal

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (nn.Transformer.generate_square_subsequent_mask(tokens.shape[1], device=tokens.device,
                                                              dtype=tokens.dtype) if self.causal else None)
        for layer in self.layers:
            tokens = layer(tokens, src_mask=mask, is_causal=self.causal)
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
    return SequenceTrunk(_Blocks(s, d_model), d_model, s.readout), d_model


def _gru(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    if s.causal:
        raise ValueError("TrunkSettings.causal is for the transformer (a GRU is causal by construction)")
    return SequenceTrunk(_Gru(s, d_model), d_model, s.readout), d_model


def _mlp(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    if s.causal or s.readout != TRUNK_READOUTS[0]:
        raise ValueError("TrunkSettings.causal / readout apply to the sequence trunks (transformer, gru), not mlp")
    return MlpTrunk(s, d_model, n_tokens), d_model


TRUNKS.register("transformer", _transformer, version=1, doc="n_layers pre-norm encoder blocks, GELU, last+mean readout")
TRUNKS.register("gru", _gru, version=1, doc="n_layers GRU over the tokens, last+mean readout")
TRUNKS.register("mlp", _mlp, version=1, doc="flatten the tokens, n_layers x (Linear, GELU, Dropout)")
