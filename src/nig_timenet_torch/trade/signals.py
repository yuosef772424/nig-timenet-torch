"""PURPOSE: The seed ensemble's live signal: cached closed 1 h candles -> training data code (build_live) -> every seed
    -> seed-mean decision margin and difficulty per coin and bar.
TAGS: live signal, seed ensemble, decision margin, difficulty, candle cache, build live, binance klines, e5
PITFALLS: the features read the WHOLE training universe (breadth / market correlation columns), so a missing coin
    changes every coin's inputs: ``predict`` refuses to give a signal when any training coin lacks a fresh newest
    bar; the Y365 scaling reads the trailing 365 days, so the cache keeps ``history_bars`` (default 9600 1 h bars,
    400 days); the open bar is never used (``recent_klines`` drops it); ``ensemble.json`` lists the seed folders, each
    a ``workflow.live_model`` folder (``live_model.json`` + ``best.pt``); the cache holds market data only, no key.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data.build import build_live
from nig_timenet_torch.data.fetch import FUTURES_KLINES, Http, recent_klines
from nig_timenet_torch.data.settings import DataSettings
from nig_timenet_torch.data.sources import frames_loader, normalize_tf
from nig_timenet_torch.data_io.asset_index import asset_ids
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.trainer.groups import row_groups
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow.live_model import LiveModel, load_live_model
from nig_timenet_torch.workflow.prediction_table import predict_table, table_meta

__all__ = ["ENSEMBLE_JSON", "Ensemble", "CandleCache", "seed_rows", "ensemble_rows", "predict"]

ENSEMBLE_JSON = "ensemble.json"
LOGITS = [f"{head_spec('decision', 'close').output_keys['logits']}_{i}" for i in range(3)]   # long, short, flat
DIFFICULTY = head_spec("difficulty", "close").output_keys["pred"]


@dataclass
class Ensemble:
    folder: Path
    spec: dict
    seeds: list[LiveModel]

    @classmethod
    def load(cls, folder, device: str = "cpu") -> "Ensemble":
        folder = Path(folder)
        spec = json.loads((folder / ENSEMBLE_JSON).read_text(encoding="utf-8"))
        seeds = [load_live_model(folder / s, device) for s in spec["seeds"]]
        coins = {tuple(m.spec["coins"]) for m in seeds}
        if len(coins) != 1:
            raise ValueError(f"{folder}: the seeds were trained on different coin lists")
        return cls(folder, spec, seeds)

    @property
    def coins(self) -> list[str]:
        return list(self.seeds[0].spec["coins"])

    @property
    def settings(self) -> DataSettings:
        return DataSettings.from_dict(self.seeds[0].spec["data_settings"])


class CandleCache:
    """Closed candles per coin in ``folder/<coin>.parquet``; ``update`` appends the bars since the last one."""

    def __init__(self, folder, history_bars: int = 9600, http: Http | None = None, url: str = FUTURES_KLINES):
        self.folder, self.history_bars, self.http, self.url = Path(folder), history_bars, http or Http(), url
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, coin: str) -> Path:
        return self.folder / f"{coin}.parquet"

    def update(self, coins, interval: str, now=None) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """({coin: frame of its last ``history_bars`` closed candles}, {coin: error})."""
        clock = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        step = pd.Timedelta(normalize_tf(interval))
        frames, errors = {}, {}
        for coin in coins:
            try:
                old = pd.read_parquet(self._path(coin)) if self._path(coin).is_file() else None
                need = self.history_bars if old is None or old.empty else \
                    min(self.history_bars, int((clock - old.index.max()) / step) + 3)
                new = recent_klines(coin, interval, max(need, 1), self.http, clock, url=self.url)
                df = new if old is None else pd.concat([old, new])
                df = df[~df.index.duplicated(keep="last")].sort_index().tail(self.history_bars)
                df.to_parquet(self._path(coin))
                frames[coin] = df
            except Exception as e:                    # a delisted coin, a rate limit: report, the caller decides
                errors[coin] = f"{type(e).__name__}: {str(e)[:200]}"
        return frames, errors


def seed_rows(lm: LiveModel, dataset: dict, device: str = "cpu") -> pd.DataFrame:
    """One seed's (time, coin, margin, difficulty) for every row of a live dataset (time major)."""
    spec = lm.spec
    lc = np.asarray(dataset["last_candles"])
    order = np.lexsort((asset_ids(dataset, np.arange(len(lc))), lc[:, TS_COL]))
    x, _ = flat_run.flat_inputs(dataset, order, spec["cross_section"], spec["coin_channel"],
                                tuple(spec["input_timeframes"]))
    meta = table_meta(dataset, order, stage="live", fold=0, train_end=spec["train_end"])
    with torch.no_grad():
        t = predict_table(lm.model, x.to(device), meta, lm.identity,
                          groups=row_groups(x) if spec["cross_section"] else None)
    lg = t[LOGITS].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return pd.DataFrame({"time": t["timestamp"], "coin": t["asset"].astype(str), "margin": p[:, 0] - p[:, 1],
                         "difficulty": t[DIFFICULTY].to_numpy()})


def ensemble_rows(ens: Ensemble, dataset: dict, device: str = "cpu") -> pd.DataFrame:
    """The seed-mean margin and difficulty per (time, coin), as the E5 readers average them."""
    parts = [seed_rows(m, dataset, device) for m in ens.seeds]
    allp = pd.concat(parts)
    return allp.groupby(["time", "coin"], as_index=False)[["margin", "difficulty"]].mean()


def complete_bars(frame: pd.DataFrame, raw_tf: str, base_tf: str) -> pd.DataFrame:
    """``frame`` (closed ``raw_tf`` candles indexed by open time) without the candles of a ``base_tf`` bar that is
    not complete yet: at 11:35 the 1 h candles 08:00-10:00 would make a 3-hour 4 h bar the model never saw."""
    if frame.empty:
        return frame
    end = frame.index.max() + pd.Timedelta(normalize_tf(raw_tf))
    return frame[frame.index < end.floor(normalize_tf(base_tf))]


def predict(ens: Ensemble, frames: dict[str, pd.DataFrame], last_n: int = 180, device: str = "cpu") -> dict:
    """{"rows": the ensemble rows of the last ``last_n`` base bars, "time": the newest bar, "latest": its rows
    indexed by coin, "skipped": {coin: why}}. Raises when a training coin is missing or not fresh."""
    s = ens.settings
    missing = [c for c in ens.coins if c not in frames]
    if missing:
        raise RuntimeError(f"no candles for training coins {missing}: every coin's inputs would change, no signal")
    frames = {c: complete_bars(f, s.source.interval, s.windows.tf_order[0]) for c, f in frames.items()}
    ds = build_live(s, frames_loader(frames, s.source), ens.coins, last_n=last_n)
    if ds["skipped_assets"]:
        raise RuntimeError(f"coins without a valid newest window: {ds['skipped_assets']}")
    rows = ensemble_rows(ens, ds, device)
    newest = rows["time"].max()
    latest = rows[rows["time"] == newest].set_index("coin")
    late = sorted(set(ens.coins) - set(latest.index))
    if late:
        raise RuntimeError(f"coins whose newest bar is older than {newest}: {late}")
    return {"rows": rows, "time": newest, "latest": latest, "skipped": {}}
