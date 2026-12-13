"""window_scale: per-window scaling of every column by its kind, a torch port of data/scaling.process_windows.

PURPOSE:  Normaliser `window_scale`: statistics over the last `stats_bars` rows, output the last `window`; one rule
          per kind (RULES), robust or minmax, constant columns -> 0, clip. `scale` is the engine the others reuse.
TAGS:     normalizer, window scale, robust, minmax, kinds, price level, log return, oscillator, clip, torch, port
PITFALLS: old -> new kinds: price_level -> price_level (centred and scaled by the median/IQR of column `price_ref`,
          or its own when price_ref = -1); price_scale (ATR...) -> price_level (centred too: a deviation);
          percent -> ratio (/10); unit_0_1 -> unit ((x-0.5)*2); osc_0_100 -> osc_0_100; osc_sym_100 and sign_robust
          -> osc_signed (sign_robust: x / (1.4826 MAD), std fallback; no centring); log_return -> the same rule;
          log_volume -> volume (the column already holds log1p, so only the per-window standardise); binary_flag ->
          flag (PASSES unchanged, the old x*2-1 is dropped); time and target pass; unit_sym, zscore, funding,
          cumulative have no new kind; nanmedian is the LOWER median (numpy averages) when values are non-finite.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from nig_timenet_torch.data.scaling import PERCENT_SCALE, SCALE_ABS_FLOOR, SCALE_REL_FLOOR
from nig_timenet_torch.data.store.columns import KINDS
from nig_timenet_torch.data.store.normalizers import NORMALIZERS

SCALERS = ("robust", "minmax")
PASS_KINDS = frozenset({"flag", "time", "target"})
MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class WindowScaleParams:
    window: int
    stats_bars: int = 0          # 0 = window
    scaler: str = "robust"       # robust (median / IQR) or minmax
    clip: float = 5.0            # 0 = no clip
    eps: float = 1e-8
    price_ref: int = -1          # column index whose statistics scale the price_level columns; -1 = each its own

    def __post_init__(self):
        if self.window < 1 or self.stats_bars < 0 or self.clip < 0:
            raise ValueError(f"window must be >= 1, stats_bars >= 0, clip >= 0: got {self}")
        if self.scaler not in SCALERS:
            raise ValueError(f"scaler must be one of {SCALERS}, got {self.scaler!r}")


def quantiles(x: torch.Tensor, qs: tuple[float, ...]) -> list[torch.Tensor]:
    """Linear-interpolated quantiles over dim 1 (numpy.percentile's rule), each (B, 1, C); sort based (no size cap)."""
    s = x.sort(dim=1).values
    n = x.shape[1]
    out = []
    for q in qs:
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        f = pos - lo
        out.append(s.narrow(1, lo, 1) * (1.0 - f) + s.narrow(1, hi, 1) * f)
    return out


def _center_scale(ref: torch.Tensor, p: WindowScaleParams) -> tuple[torch.Tensor, torch.Tensor]:
    if p.scaler == "robust":
        q25, q50, q75 = quantiles(ref, (0.25, 0.5, 0.75))
        c, rng = q50, q75 - q25
    else:
        c = ref.amin(dim=1, keepdim=True)
        rng = ref.amax(dim=1, keepdim=True) - c
    return c, torch.clamp(torch.maximum(rng, c.abs() * SCALE_REL_FLOOR), min=SCALE_ABS_FLOOR)


def _price_level(xo, xs, p):
    c, s = _center_scale(xs, p)
    return (xo - c) / s


def _standardize(xo, xs, p):
    if p.scaler == "minmax":
        lo, hi = xs.amin(dim=1, keepdim=True), xs.amax(dim=1, keepdim=True)
        return (xo - lo) / (hi - lo + p.eps)
    q25, q50, q75 = quantiles(xs, (0.25, 0.5, 0.75))
    return (xo - q50) / torch.clamp(q75 - q25, min=SCALE_ABS_FLOOR)


def _sign_robust(xo, xs, p):
    mag = MAD_TO_STD * quantiles(xs.abs(), (0.5,))[0]
    fallback = xs.std(dim=1, unbiased=False, keepdim=True)
    return xo / torch.where(mag < p.eps, torch.clamp(fallback, min=p.eps), mag)


#: kind -> rule(xo (B, window, k), xs (B, stats, k), p) -> normalised xo; PASS_KINDS are handled before any rule
RULES: dict[str, Callable] = {
    "price_level": _price_level,
    "osc_0_100": lambda xo, xs, p: (xo - 50.0) / 50.0,
    "osc_signed": _sign_robust,
    "log_return": _sign_robust,
    "ratio": lambda xo, xs, p: xo / PERCENT_SCALE,
    "unit": lambda xo, xs, p: (xo - 0.5) * 2.0,
    "volume": _standardize,
}


def _fill_non_finite(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Non-finite values -> the column's median over the statistics rows (0 if there is none)."""
    finite = torch.isfinite(x)
    if bool(finite.all()):
        return x
    med = torch.nanmedian(torch.where(finite[:, -rows:], x[:, -rows:], torch.full_like(x[:, -rows:], float("nan"))),
                          dim=1, keepdim=True).values
    return torch.where(finite, x, torch.nan_to_num(med, nan=0.0))


def scale(x: torch.Tensor, kinds: tuple[str, ...], p: WindowScaleParams, rules: dict[str, Callable],
          limits: dict[str, str] | None = None) -> torch.Tensor:
    """The shared engine: fill, per-kind rules on column groups, constant columns to 0, clip per kind (`limits` names
    the param holding another clip for a kind). Unknown or rule-less kinds raise."""
    stats = p.stats_bars or p.window
    need = max(p.window, stats)
    if x.ndim != 3 or x.shape[1] < need or x.shape[2] != len(kinds):
        raise ValueError(f"x must be (B, >= {need}, {len(kinds)}) for window {p.window}, stats_bars {stats}; "
                         f"got {tuple(x.shape)}")
    bad = sorted({k for k in kinds if k not in PASS_KINDS and k not in rules})
    if bad:
        raise ValueError(f"no rule for kind(s) {bad}; known kinds {list(KINDS)}, rules for {sorted(rules)}")
    x = _fill_non_finite(x, stats)
    xo, xs = x[:, -p.window:], x[:, -stats:]
    degenerate = xs.amax(dim=1, keepdim=True) == xs.amin(dim=1, keepdim=True)
    ref = xs[:, :, p.price_ref:p.price_ref + 1] if p.price_ref >= 0 else None
    out = xo.clone()
    limits = limits or {}
    groups: dict[str, list[int]] = {}
    for j, k in enumerate(kinds):
        groups.setdefault(k, []).append(j)
    for kind, idx in groups.items():
        if kind in PASS_KINDS:
            continue
        i = torch.as_tensor(idx, device=x.device)
        sub_s = xs.index_select(2, i)
        sub_s = ref.expand(-1, -1, len(idx)) if (ref is not None and kind == "price_level") else sub_s
        y = rules[kind](xo.index_select(2, i), sub_s, p)
        y = torch.where(degenerate.index_select(2, i), torch.zeros_like(y), y)
        lim = float(getattr(p, limits.get(kind, "clip")))
        y = torch.nan_to_num(y, nan=0.0, posinf=lim, neginf=-lim)
        out[:, :, i] = y.clamp(-lim, lim) if lim else y
    return out


@NORMALIZERS.register("window_scale", params=WindowScaleParams,
                      description="per-window robust/minmax scaling by kind, statistics over the last stats_bars rows",
                      fit=lambda sample_x, kinds, p: {})
def window_scale(x: torch.Tensor, kinds: tuple[str, ...], p: WindowScaleParams, state: dict) -> torch.Tensor:
    return scale(x, kinds, p, RULES)
