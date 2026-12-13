"""The store end to end with the REAL components: csv_files in the downloader's format, every catalog QC check, a
delisted coin whose archive months are padded with flat zero-volume bars, `store-info` and a larger frame."""

import csv
import gzip

import numpy as np

from nig_timenet_torch.data.cli import main
from nig_timenet_torch.data.fetch import CSV_HEADER, fmt_dt
from nig_timenet_torch.data.store.reader import open_store

M15 = 900_000
T0 = 1_704_067_200_000          # 2024-01-01 00:00 UTC


def write_coin(path, n_live, n_dead, seed):
    rng = np.random.default_rng(seed)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.01, n_live)))
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for i in range(n_live + n_dead):
            ts = T0 + i * M15
            if i < n_live:
                c, o = close[i], close[i - 1] if i else close[0]
                row = [o, max(o, c) * 1.002, min(o, c) * 0.998, c, 100.0 + i]
            else:                                                       # the archive's padding after a delisting
                row = [close[-1]] * 4 + [0.0]
            w.writerow([ts, fmt_dt(ts), *row, row[3] * row[4], 5, row[4] / 2, row[3] * row[4] / 2])


def test_real_components_mark_the_dead_tail_and_resample(tmp_path, capsys):
    raw = tmp_path / "raw" / "candles"
    raw.mkdir(parents=True)
    write_coin(raw / "LIVEXUSDT.csv.gz", 960, 0, 1)
    write_coin(raw / "DEADXUSDT.csv.gz", 480, 800, 2)                  # 800 flat bars > 168 h = 672 bars of 15m
    out = tmp_path / "store"
    assert main(["store", "--set", f'source={{"name": "csv_files", "params": {{"root": "{tmp_path / "raw"}"}}}}',
                 "--set", f"out={out}", "--set", 'coins=["LIVEXUSDT", "DEADXUSDT"]', "--set", "workers=2"]) == 0
    st = open_store(out)
    assert set(st.manifest["qc"]) >= {"stale", "bad_ohlc", "bad_volume", "off_grid", "after_gap"}
    dead = st.qc("DEADXUSDT", "stale")
    assert dead[:480].sum() == 0 and dead[480:].all()
    assert st.qc("LIVEXUSDT", "stale").sum() == 0
    assert st.info("DEADXUSDT")["last_real_ts"] == T0 + 479 * M15
    hour = st.bars("LIVEXUSDT", frame="1h")
    base = st.bars("LIVEXUSDT")
    assert len(hour["ts"]) == 240 and hour["high"][0] == base["high"][:4].max() and hour["volume"][1] == base[
        "volume"][4:8].sum()
    capsys.readouterr()
    assert main(["store-info", "--store", str(out), "--frame", "4h"]) == 0
    text = capsys.readouterr().out
    assert "2 coins, 2,240 rows of 15m" in text and "frame 4h: 140 full bars; marked:" in text
    assert "stale 50" in text and "1 coins with stale bars" in text
    assert "DEADXUSDT: 800 / 1,280, last real trade 2024-01-05 23:45" in text
