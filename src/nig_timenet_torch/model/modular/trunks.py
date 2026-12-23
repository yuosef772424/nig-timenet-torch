"""Modular model trunks

PURPOSE: Trunks of the modular model: tokens (B, P, d) -> h (B, d); transformer (torch layer or RelativeGQAttention
    blocks), gru, mlp; readout last+mean or the last token; optional causal attention.
TAGS: trunk, transformer, gru, mlp, readout, tokens, modular model, relative attention
PITFALLS: n_heads must divide d_model (transformer); ``attention`` "relative_gqa" swaps only the attention (blocks
    stay pre-norm LayerNorm + GELU feed-forward) and has no fused eval path, so it is slower than the torch layer; the
    stem's tokens stay in the Flow, only `h` is written; the mlp trunk is tied to the number of tokens (the window
    length), the others are not.
"""

import torch
from torch import nn

from nig_timenet_torch.model.layers import RelativeGQAttention
from nig_timenet_torch.model.modular.registry import TRUNKS
from nig_timenet_torch.model.modular.settings import TRUNK_ATTENTIONS, TRUNK_READOUTS, TrunkSettings

__all__ = ["SequenceTrunk", "MlpTrunk", "RelativeBlock"]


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


class RelativeBlock(nn.Module):
    """The torch layer's pre-norm structure with ``RelativeGQAttention`` as the attention:
    x = x + drop(attn(norm1(x))); x = x + drop(linear2(drop(gelu(linear1(norm2(x)))))). Causality lives inside the
    attention (its own mask), so the block is called without a mask."""

    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = RelativeGQAttention(d_model, s.n_heads, s.n_kv_heads, s.max_rel_pos, causal=s.causal)
        self.ffn = nn.Sequential(nn.Linear(d_model, s.ffn_mult * d_model), nn.GELU(), nn.Dropout(s.dropout),
                                 nn.Linear(s.ffn_mult * d_model, d_model))
        self.drop1, self.drop2 = nn.Dropout(s.dropout), nn.Dropout(s.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        return x + self.drop2(self.ffn(self.norm2(x)))


class _Blocks(nn.Module):
    def __init__(self, s: TrunkSettings, d_model: int):
        super().__init__()
        if d_model % s.n_heads:
            raise ValueError(f"transformer trunk: n_heads {s.n_heads} must divide d_model {d_model}")
        self.relative = s.attention == TRUNK_ATTENTIONS[1]
        self.layers = nn.ModuleList(
            RelativeBlock(s, d_model) if self.relative else
            nn.TransformerEncoderLayer(d_model, s.n_heads, dim_feedforward=s.ffn_mult * d_model, dropout=s.dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(s.n_layers))
        self.causal = s.causal

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.relative:
            for layer in self.layers:
                tokens = layer(tokens)
            return tokens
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


def _transformer_only(s: TrunkSettings, kind: str) -> None:
    if s.attention != TRUNK_ATTENTIONS[0] or s.n_kv_heads is not None:
        raise ValueError(f"TrunkSettings.attention / n_kv_heads are for the transformer trunk, not {kind}")


def _gru(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    if s.causal:
        raise ValueError("TrunkSettings.causal is for the transformer (a GRU is causal by construction)")
    _transformer_only(s, "gru")
    return SequenceTrunk(_Gru(s, d_model), d_model, s.readout), d_model


def _mlp(s: TrunkSettings, d_model: int, n_tokens: int) -> tuple[nn.Module, int]:
    _transformer_only(s, "mlp")
    if s.causal or s.readout != TRUNK_READOUTS[0]:
        raise ValueError("TrunkSettings.causal / readout apply to the sequence trunks (transformer, gru), not mlp")
    return MlpTrunk(s, d_model, n_tokens), d_model


TRUNKS.register("transformer", _transformer, version=1,
                doc="n_layers pre-norm encoder blocks, GELU, last+mean readout; attention relative_gqa = "
                    "RelativeGQAttention (relative-position bias, optional grouped K / V heads)")
TRUNKS.register("gru", _gru, version=1, doc="n_layers GRU over the tokens, last+mean readout")
TRUNKS.register("mlp", _mlp, version=1, doc="flatten the tokens, n_layers x (Linear, GELU, Dropout)")
