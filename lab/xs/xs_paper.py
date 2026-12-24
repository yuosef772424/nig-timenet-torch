"""The paper book of MASTERENS (docs/audit/2026-12-23-master-paper/PREREGISTERED.md): the frozen model of the exam on
days after it was frozen. No money, no training, no GPU.

``python lab/xs/xs_paper.py ROOT [--ledger docs/paper/masterens] [--start 2026-12-24] [--end DAY]``
Fetches the last months from Binance's public archive into ROOT, writes the positions of every new day once
(``positions.csv``, never rewritten) and the result of each day (``days.csv``). A day is ``final`` when the funding of
its month is published; until then its funding counts as 0. The archive has a day's candles on the next day."""
import argparse
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_fetch as F  # noqa: E402
import xs_master as M  # noqa: E402
import xs_run as R  # noqa: E402

FROZEN = Path(__file__).parent / "frozen_masterens"
SEEDS, SHARES, WARM = (2, 3, 4, 5), {"all": 0.10, "open": 0.10}, 210
DAILY = F.KLINES.replace("/monthly/", "/daily/")


def fetch(root: Path, first: pd.Timestamp, last: pd.Timestamp) -> None:
    """4 h candles of ``first`` .. ``last`` for every USDT perpetual: whole months, then the days no month file has."""
    for d in ("raw4h", "fund", "zip"):
        (root / d).mkdir(parents=True, exist_ok=True)
    s = F.session()
    names = F.listing(s, F.KLINES, f"<Prefix>{F.KLINES}([^/<]+)/</Prefix>")
    coins = [c for c in names if re.fullmatch(r"[A-Z0-9]+USDT", c)]

    def grab(key: str) -> bytes | None:
        p = root / "zip" / key.rsplit("/", 1)[1]
        if not p.exists():
            r = s.get(F.FILES + key, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            p.write_bytes(r.content)
        z = zipfile.ZipFile(p)
        return z.read(z.namelist()[0])

    def bars(raw: bytes) -> pd.DataFrame:
        d = pd.read_csv(io.BytesIO(raw), header=0 if raw[:4] == b"open" else None, names=F.COLS)
        return d[["t", "o", "h", "l", "c", "qv", "n", "tbq"]].astype(float)

    def one(c: str) -> int:
        got, fund = [], []
        for q in pd.period_range(first, last, freq="M"):
            raw = grab(f"{F.KLINES}{c}/4h/{c}-4h-{q}.zip")
            if raw is not None:
                got.append(bars(raw))
                pay = grab(f"{F.FUNDING}{c}/{c}-fundingRate-{q}.zip")
                fund += [] if pay is None else [pd.read_csv(io.BytesIO(pay))]
            elif q >= last.to_period("M") - 1:                     # the month is not published yet: its days
                days = pd.date_range(q.start_time, min(q.end_time.normalize(), last), freq="D")
                got += [bars(r) for r in (grab(f"{DAILY}{c}/4h/{c}-4h-{d.date()}.zip") for d in days) if r is not None]
        if got:
            pd.concat(got).drop_duplicates("t").sort_values("t").to_parquet(root / "raw4h" / f"{c}.parquet")
        if fund:
            pd.concat(fund).to_parquet(root / "fund" / f"{c}.parquet")
        return bool(got)

    with ThreadPoolExecutor(32) as ex:
        print(f"{sum(ex.map(one, coins))} of {len(coins)} coins have candles", flush=True)


def signal(m: dict, uni: pd.DataFrame, x: np.ndarray, names: list[str], days: np.ndarray) -> list[pd.DataFrame]:
    """The daily percentile ranks of each frozen seed on the rows ``days``."""
    sys.path.insert(0, str(FROZEN))
    from master import MASTER
    z = np.load(FROZEN / "weights.npz")
    if list(z["names"]) != names:
        raise SystemExit("the features are not the ones the model was trained on")
    sealed = set(json.loads(F.HOLDOUT.read_text())["sealed"])
    free = [c for c in uni.columns if c not in sealed]             # the market columns of the training
    mk = M.market({k: v[free] for k, v in m.items()}, uni[free])
    u, out = uni.to_numpy(), []
    x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
    x[~np.isfinite(x)] = np.nan
    x = np.nan_to_num(np.clip((x - z["med"]) / z["mad"], -3, 3)).astype(np.float32)
    for k in SEEDS:
        net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                     gate_input_start_index=158, gate_input_end_index=221, beta=5)
        net.load_state_dict({n.split("/", 1)[1]: torch.from_numpy(z[n]) for n in z.files if n.startswith(f"s{k}/")})
        net.eval()
        s = np.full(u.shape, np.nan, np.float32)
        with torch.no_grad():
            for d in days:
                c = np.flatnonzero(u[d])
                if len(c) >= 20:
                    s[d, c] = net(torch.from_numpy(x[d - M.BACK + 1:d + 1][:, c].transpose(1, 0, 2).copy())).numpy()
        out.append(pd.DataFrame(s, uni.index, uni.columns).where(uni).rank(axis=1, pct=True))
    return out


def add_days(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append the days ``old`` does not have; a recorded day is never changed."""
    return pd.concat([old, new[~new["day"].isin(set(old["day"]))]], ignore_index=True)


def results(pos: pd.DataFrame, m: dict, paid: pd.Period) -> pd.DataFrame:
    """Day rows of each book from its RECORDED positions; the first day pays the whole entry."""
    rows = []
    for name, p in pos.groupby("book"):
        days = pd.DatetimeIndex(sorted(p["day"].unique()))
        w = p.pivot(index="day", columns="coin", values="w").reindex(index=days, columns=m["px"].columns).fillna(0.0)
        zero = pd.DataFrame(0.0, [days[0] - X.DAY], w.columns)
        r = B.pnl(pd.concat([zero, w]), {k: m[k].reindex(days.insert(0, days[0] - X.DAY)) for k in ("px", "fund")})
        if days[-1] + X.DAY in m["px"].index and m["px"].loc[days[-1] + X.DAY].notna().any():
            raise SystemExit("positions are missing for a day whose prices are known")
        r = r.loc[days[0]:]
        rows.append(r.assign(book=name, final=[(d + X.DAY).to_period("M") <= paid for d in r.index]))
    return pd.concat(rows).rename_axis("day").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--ledger", type=Path, default=Path("docs/paper/masterens"))
    ap.add_argument("--start", default="2026-12-24")
    ap.add_argument("--end", default=str((pd.Timestamp.now("UTC").tz_localize(None).normalize() - X.DAY).date()),
                    help="the last day whose candles are used")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    start, last = pd.Timestamp(a.start), pd.Timestamp(a.end)
    if not a.no_fetch:
        fetch(a.root, start - pd.Timedelta(days=WARM), last)
    m, uni, names, x, _ = R.prepare(str(a.root), Path("."), holdout=True)
    days = np.flatnonzero(uni.index >= start - pd.Timedelta(days=B.HOLD - 1))
    ranks = signal(m, uni, x, names, days)
    sig = sum(ranks[1:], ranks[0]) / len(ranks)
    sealed = uni.columns.isin(json.loads(F.HOLDOUT.read_text())["sealed"])
    new = []
    for name, u in (("all", uni), ("open", uni & ~sealed)):
        w = B.weights(sig, m, u, SHARES[name]).loc[start:].stack().rename("w")
        w = w.rename_axis(["day", "coin"]).reset_index()
        new.append(w[w["w"] != 0].assign(book=name))
    a.ledger.mkdir(parents=True, exist_ok=True)
    f = a.ledger / "positions.csv"
    pos = pd.concat(new, ignore_index=True)[["day", "book", "coin", "w"]]
    pos["w"] = pos["w"].round(8)
    if f.exists():
        old = pd.read_csv(f, parse_dates=["day"])
        both = old.merge(pos, on=["day", "book", "coin"], how="inner", suffixes=("", "_now"))
        print(f"recorded rows {len(old)}, found again {len(both)}, "
              f"largest change {(both.w - both.w_now).abs().max():.1e}")
        pos = add_days(old, pos)
    pos.to_csv(f, index=False)
    paid = [p.stem.rsplit("-fundingRate-", 1)[1] for p in (a.root / "zip").glob("BTCUSDT-fundingRate-*.zip")]
    res = results(pos, m, max(map(pd.Period, paid)))
    res.to_csv(a.ledger / "days.csv", index=False)
    for name, r in res.groupby("book"):
        n, eq = r["net"], (1 + r["net"]).cumprod()
        print(f"{name}: {len(n)} days {r.day.iloc[0].date()} .. {r.day.iloc[-1].date()}, net {n.mean() * 100:+.3f} % a "
              f"day, sum {n.sum() * 100:+.2f} %, largest fall {(1 - eq / eq.cummax().clip(lower=1)).max() * 100:.1f} %"
              f", days not final {int((~r['final']).sum())}")


if __name__ == "__main__":
    main()
