"""PURPOSE: E5 test environment (2026-12-06): the E4 synthetic panel whose coin-specific signal flips with an
    OBSERVABLE market regime (calm / volatile): pooled IC ~ 0, strong inside each regime. Known answer for a MoE.
TAGS: synthetic data, e5 environment, market regime, regime switching, markov chain, mixture of experts, known ic,
    oracle, panel, contract artifact
PITFALLS: the regime id (``oracle_regime_id``) and the planted features (``oracle_f1``, ``oracle_f2``) are label-side
    data, never a model input; the regime is readable only from the market channel (realised volatility of the
    window), by design. With the default flip the pooled IC is not exactly 0: it is about the IC of f1 times the gap
    between the two regimes' shares of rows (a finite sample has unequal shares). The regime is one persistent
    per-bar Markov chain read at the first bar of each block (a block = ``horizon`` bars = one regime).

E5 = E4 (``data_io.synthetic_panel``: market factor, beta per coin, shared volatility, coin-specific drift) with
two changes, both made through the E4 simulator: the market factor's sd of block d is multiplied by
``market_vol_by_regime[regime_d]``, and the drift is ``a * sqrt(h) * sigma_i * v * (c1 * f1 + c2 * f2)`` with
``(c1, c2) = signal_by_regime[regime_d]``, ``f1`` = E4's feature (standardised sum of the last ``signal_bars``
specific innovations) and ``f2`` the same sum over the ``signal_bars`` bars before those (independent of f1).
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import LAST_COLUMNS, reg_label_key
from nig_timenet_torch.data_io import synthetic_panel as panel
from nig_timenet_torch.data_io.synthetic import ORACLE_PREFIX, dataset_from_rows, oracle_keys, sim_rows
from nig_timenet_torch.data_io.synthetic_panel import PanelSyntheticSettings, specific_signal
from nig_timenet_torch.stats import metrics

__all__ = ["RegimeSyntheticSettings", "build_regime_synthetic", "write_regime_synthetic", "regime_summary",
           "regime_path", "block_features", "REGIME_ID_KEY"]

#: the dataset column that holds the true regime of every row (an oracle column: never a model input)
REGIME_ID_KEY = f"{ORACLE_PREFIX}regime_id"


@dataclass(frozen=True)
class RegimeSyntheticSettings(PanelSyntheticSettings):
    vol_sd: float = 0.2                # E4 has 0.35; less shared-volatility noise keeps the regime readable
    n_regimes: int = 2
    stay_prob: float = 0.98            # per bar: P(the next bar has the same regime)
    market_vol_by_regime: tuple = (1.0, 2.5)              # sd multiplier of the market factor, per regime
    signal_by_regime: tuple = ((1.0, 0.0), (-1.0, 0.0))   # per regime: coefficients of (f1, f2) in the drift

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.n_regimes, bool) or not isinstance(self.n_regimes, int) or self.n_regimes < 2:
            raise ValueError(f"RegimeSyntheticSettings.n_regimes must be an integer >= 2, got {self.n_regimes!r}")
        if not 0.0 < self.stay_prob < 1.0:
            raise ValueError("RegimeSyntheticSettings.stay_prob must be in (0, 1)")
        vol = tuple(float(v) for v in self.market_vol_by_regime)
        sig = tuple(tuple(float(x) for x in c) for c in self.signal_by_regime)
        if len(vol) != self.n_regimes or len(sig) != self.n_regimes or any(len(c) != 2 for c in sig):
            raise ValueError("market_vol_by_regime needs n_regimes values and signal_by_regime n_regimes pairs "
                             "(coefficients of f1, f2)")
        if min(vol) <= 0:
            raise ValueError("market_vol_by_regime values must be > 0")
        if self.window < 2 * self.signal_bars:
            raise ValueError("f2 reads the signal_bars bars before f1: need window >= 2 * signal_bars")
        object.__setattr__(self, "market_vol_by_regime", vol)         # JSON lists become tuples (frozen, hashable)
        object.__setattr__(self, "signal_by_regime", sig)


def regime_path(s: RegimeSyntheticSettings) -> np.ndarray:
    """The regime id of every block (burn-in included): a per-bar Markov chain (stay with ``stay_prob``, else jump to
    a uniformly chosen other regime) on its own RNG stream of ``seed``, read at the first bar of each block."""
    rng = np.random.default_rng((s.seed, 5))
    n_bars = s.burn_in_bars + s.n_bars
    u, jump = rng.random(n_bars), rng.integers(1, s.n_regimes, n_bars)
    chain = np.zeros(n_bars, dtype=np.int64)
    chain[0] = rng.integers(0, s.n_regimes)
    for i in range(1, n_bars):
        chain[i] = chain[i - 1] if u[i] < s.stay_prob else (chain[i - 1] + jump[i]) % s.n_regimes
    return chain[::s.horizon]


def block_features(eps: np.ndarray, t: int, signal_bars: int) -> tuple[np.ndarray, np.ndarray]:
    """(f1, f2) at bar ``t``: E4's feature, and the same over the ``signal_bars`` bars before it."""
    return specific_signal(eps, t, signal_bars), specific_signal(eps, t - signal_bars, signal_bars)


def _simulate(s: RegimeSyntheticSettings) -> dict:
    reg = regime_path(s)
    coef = np.asarray(s.signal_by_regime, np.float64)

    def signal(eps, t):
        f1, f2 = block_features(eps, t, s.signal_bars)
        c = coef[reg[(t + 1) // s.horizon]]
        return c[0] * f1 + c[1] * f2

    sim = panel._simulate(s, market_mult=np.asarray(s.market_vol_by_regime)[reg], signal_fn=signal)
    sim["regime_id"] = reg
    return sim


def regime_summary(ds: dict) -> dict:
    """Per regime (keys ``"0"``, ``"1"``, ...) and ``"pooled"``: ``rows``, ``share`` of rows, ``oracle_rank_ic`` (rank
    IC inside the timestamp of the oracle mean with the close label; a timestamp lies in one regime) and
    ``market_vol`` (sd of the market factor's log move per bar over the timestamps of the regime)."""
    y = np.asarray(ds[reg_label_key("close")], np.float64)
    mean = np.asarray(ds[oracle_keys("close")[0]], np.float64)
    ts = np.asarray(ds["last_candles"])[:, LAST_COLUMNS.index("timestamp")].astype(np.int64)
    rid = np.asarray(ds[f"{ORACLE_PREFIX}regime_id"])
    market = np.asarray(ds[f"{ORACLE_PREFIX}market"], np.float64)
    h = int(ds["synthetic"]["settings"]["horizon"])
    out = {}
    for name, m in [(str(r), rid == r) for r in range(int(rid.max()) + 1)] + [("pooled", np.ones(len(y), bool))]:
        per_ts = pd.Series(market[m]).groupby(ts[m]).first().to_numpy()      # one market move per timestamp
        out[name] = {"rows": int(m.sum()), "share": float(m.mean()),
                     "oracle_rank_ic": metrics.rank_ic(y[m], mean[m], ts[m]) if m.any() else float("nan"),
                     "market_vol": float(per_ts.std() / math.sqrt(h)) if len(per_ts) > 1 else float("nan")}
    return out


def build_regime_synthetic(settings: RegimeSyntheticSettings | None = None) -> dict:
    """The E5 dataset dict: E4's keys and oracle columns, plus ``oracle_regime_id`` (the true regime of the row's
    block), ``oracle_f1`` and ``oracle_f2`` (the planted features); ``synthetic['regime']`` = ``regime_summary``."""
    s = settings or RegimeSyntheticSettings()
    sim = _simulate(s)
    ds = dataset_from_rows(s, sim_rows(s, sim), sim["kappa"], "nig_timenet_torch.data_io.synthetic_regime")
    panel.add_panel_oracles(ds, s, sim)
    h = s.horizon
    blocks = np.arange(s.burn_in_bars // h, (s.burn_in_bars + s.n_bars) // h)
    feats = [block_features(sim["eps"], int(d * h - 1), s.signal_bars) for d in blocks]
    ds[REGIME_ID_KEY] = np.repeat(sim["regime_id"][None, blocks], s.n_coins, axis=0).reshape(-1)
    ds[f"{ORACLE_PREFIX}f1"] = np.stack([f[0] for f in feats], axis=1).reshape(-1)
    ds[f"{ORACLE_PREFIX}f2"] = np.stack([f[1] for f in feats], axis=1).reshape(-1)
    ds["environment"] = {"name": "E5", "coins": [b["name"] for b in ds["asset_bounds"]],
                         "rows": int(len(ds["last_candles"]))}
    ds["synthetic"]["regime"] = regime_summary(ds)
    return ds


def write_regime_synthetic(out_dir, settings: RegimeSyntheticSettings | None = None, *, source_commit: str = "",
                           overwrite: bool = False) -> dict:
    """Build E5 and write it as a contract artifact (rule D1) that ``data_io.load_dataset`` reads; returns the
    manifest. ``source_commit`` "" = the git HEAD of this package."""
    from nig_timenet_torch.data_io.artifact_writer import write_artifact

    return write_artifact(build_regime_synthetic(settings), out_dir, source_commit=source_commit, overwrite=overwrite,
                          producer="nig_timenet_torch.data_io.synthetic_regime")
