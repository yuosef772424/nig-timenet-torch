# Architecture notes for the owner's supervised redesign (2026-12-20; NOTES ONLY, no code changed)

Branch read: `origin/claude/keen-galileo-pw1tkd`. Owner's three requested changes are at the end (section 3).

## 0. Correction of an earlier answer
The earlier answer "the model has SwiGLU" is true only of the OLD model (`model/builder.py`, `model/layers.py:239`,
`ffn="swiglu"`). The MODULAR model (`model/modular/`, used by every recent run: E5, XSCENTER, LONGHORIZON) has NO
SwiGLU: its transformer trunk is `nn.TransformerEncoderLayer(..., activation="gelu", norm_first=True)`
(`modular/trunks.py:45`), feed-forward width `ffn_mult * d_model` (default 2 x 32).

## 1. The modular model, stage by stage (defaults of `modular/settings.py`)
Window (B, T, F) -> **stem** -> tokens (B, P, 32) -> **trunk** -> h (B, 32) -> **towers** -> **heads** -> outputs.

1. **Stem** (`stems.py`, `patch_linear`): input scaler (`train_std`, fitted on TRAIN) -> optional cross input
   (`relative`: own, own - group mean, z, group mean per timestamp) -> optional bin encoder (ple / slot) -> patches of
   4 bars, stride 2 -> Linear to d_model 32 -> learned positions -> dropout 0.1.
2. **Trunk** (`trunks.py`): `transformer` (2 pre-norm layers, 4 heads, GELU FFN 2 x d), or `gru`, or `mlp`.
   Readout: `last_mean` = Linear(concat(last token, mean token)) + GELU (default) or `last` = last token alone.
   `causal` masks attention to earlier tokens (transformer only).
3. **Towers** (`towers.py`): four small MLPs (`mean`, `uncertainty`, `confidence`, `classification`; depth 1,
   width 32, GELU, dropout 0.1) + an optional `decision` tower. `trunk_grad` routes the gradient: mean and
   classification 1.0 (they train the trunk); uncertainty, confidence, decision 0.0 (own layers only).
4. **Heads** (`head_parts.py`): per target in `heads.targets` (default high, low, close): NIG head (mu, nu, alpha,
   beta, in label units mu x s), confidence head, binary class head (up / down); optional decision head
   (long / short / flat logits). Options: `ordered_means`, `mean_layer` (linear / bayes), `mean_init`,
   `mean_scale`, `mean_center` (`group_median` = XSCENTER).
5. **Trunk objective** (`objectives.py`): `difficulty` head on h predicting log(|label - ridge| + eps); the trunk
   also learns volatility from it.
6. **Optional stages**: routed experts + router (`experts.py`, `competition.py`, `wta.py`, presets moe2 / comp2 / wta4),
   regime channel (`regime.py`), `x.tail` (last bars read by the towers, preset `tail4`).
7. **Losses** (`trainer/tasks.py`): one NIG loss per target, class loss, decision loss, difficulty loss, KL for bayes.

## 2. What already exists for the owner's three changes
| change | existing switch | gap |
|---|---|---|
| outputs from the last sample | preset `causal_last` = `trunk.causal True` + `trunk.readout "last"` (D-060, CAUSALLAST: IC +0.0010, "no worse", not confirmed on folds 3-6) | with a GRU `readout "last"` works but `causal` raises (a GRU is causal already). The stem's patches still mix 4 bars, so "last sample" = last PATCH token. |
| remove SwiGLU | old model: `ffn="none"` (attention only). Modular model: nothing to remove | to drop the feed-forward in the modular trunk a new attention-only block is needed (`ffn_mult` must be > 0, `_positive` in `TrunkSettings.__post_init__`). Decide first which model the owner means. |
| remove high / low outputs | `heads.targets = ("close",)` is accepted by `HeadSettings` (`ordered_means` must stay False) | data labels, trainer tasks, evals, the ridge target of the difficulty objective, the E5 reader and `trade/` may read high / low: needs a grep and a test run before it is claimed to work. |

## 3. Notes for the later edit (lead's view, with evidence)
- **N1 last sample only.** Evidence for: `causal_last` costs no IC (+0.0010 on 15 pairs). Evidence against a claim of
  gain: the better quintile spread did not repeat on folds 3-6. Treat as a simplification, not an improvement.
  Open design choice for the owner: last PATCH token (today) or a stem with `patch_len` 1 so the readout is truly the
  last bar.
- **N2 SwiGLU.** On the modular model the question is moot (GELU FFN). If the owner wants the FFN gone, the cheap
  arm is an attention-only block; if SwiGLU is wanted back, a SwiGLU block is a small change. One arm each, same seeds.
- **N3 no high / low.** Cost to know before deleting: the high / low heads rank the coming range (IC 0.58-0.70,
  `cs-hl-001/002`) but a trailing EWMA of ranges matches them (IC 0.71, `hlb2-001`), and they did not help E5
  (F_asym FAILS). So the loss in information is small; the close head's sigma already carries volatility
  (`sigma-check-001`: real clustering, NATR forecasts size better). The BAND book (`band-001`, needs high / low) fails
  anyway. Risk: `ordered_means` and the difficulty objective's choice of target; the sealed-period E5 line is closed.
- **N4 keep in view while editing.** 1-bar horizon cannot pay 4 sides (`longhorizon-001`): IC rises to 0.08-0.14 at
  24 bars, so the redesign should be read at 6 / 24 bars on folds 3-6, not folds 0-2 only.
- **N5 untested here.** Nothing in this note was run; line numbers are from branch `keen-galileo-pw1tkd`.

Register rows to add to `docs/plans/IDEAS.md` when the owner agrees (not added: the file is the lead's register): LASTONLY
(N1), NOFFN (N2), CLOSEONLY (N3).

## Update 2026-12-20 (later): done on the owner's instruction
- Built: `trunk.attention "relative_gqa"` (+ `n_kv_heads`, `max_rel_pos`) in `modular/trunks.py` / `settings.py`, OFF by
  default (D-061, test `test_relative_attention.py`). Nothing trained.
- Settled by the owner: shape (n, 32, 256) = 32 tokens, d_model 256; the last-token readout is `trunk.readout "last"`
  (`x[:, -1]`); 32 tokens on a 32-bar window means `stem.patch_len 1`, `stem.patch_stride 1`.
- Still open: SwiGLU (old or modular model?), removing high / low.
