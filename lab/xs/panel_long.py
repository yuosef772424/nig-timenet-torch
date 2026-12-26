"""Round LOSS080, part F: the panel's data built again with a longer label. ``PYTHONPATH=src:lab/n9 python lab/xs/panel_long.py RAW4H COINS.txt OUT BARS``
RAW4H: COIN.parquet with t (ms), h, l, c. COINS.txt: the coins the recorded panel traded, one a line. Inputs as in ``lab/n9/old_art.py`` (32 bars of high, low,
close); high, low and close are read over the next BARS bars of 4 h. No bar from 2026-07-01 on is read."""
import sys
from pathlib import Path

import old_art as O
import pandas as pd

from nig_timenet_torch.data_io.artifact_writer import write_artifact

END = pd.Timestamp("2026-07-01", tz="UTC")


def main() -> None:
    raw, coins, out, bars = Path(sys.argv[1]), Path(sys.argv[2]).read_text().split(), Path(sys.argv[3]), int(sys.argv[4])
    got = {}
    for c in coins:
        d = pd.read_parquet(raw / f"{c}.parquet", columns=["t", "h", "l", "c"])
        d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms", utc=True)
        got[c] = d[~d.index.duplicated() & (d.index < END)]
    days = pd.date_range(O.FIRST, max(d.index.max() for d in got.values()), freq=O.BAR)
    g = {k: pd.DataFrame({c: d[k[0]] for c, d in got.items()}).reindex(days) for k in ("high", "low", "close")}
    O.H = bars
    m = write_artifact(O.build(g, None), out, source_commit="0" * 40, producer="lab/xs/panel_long.py", overwrite=True)["export"]
    print(m["rows"], "rows", len(m["coins"]), "coins to", m["max_window_time"], m["data_sha256"][:12])


if __name__ == "__main__":
    main()
