"""Download monthly 1h spot klines from data.binance.vision into one CSV per symbol."""
import io, sys, zipfile, urllib.request
import pandas as pd

COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tb", "tq", "ig"]

def month_range(start, end):
    return [f"{p.year}-{p.month:02d}" for p in pd.period_range(start, end, freq="M")]

def fetch(sym, start, end, out):
    frames = []
    for m in month_range(start, end):
        url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip"
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:  # missing month
            print("skip", sym, m, e); continue
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    ot = df["open_time"].astype("int64")
    ot = ot.where(ot < 10**14, ot // 1000)  # 2025+ files use microseconds
    df["open_time"] = ot
    df = df[["open_time", "open", "high", "low", "close", "volume"]].drop_duplicates("open_time").sort_values("open_time")
    df.to_csv(out, index=False)
    print(sym, len(df), pd.to_datetime(df.open_time.iloc[0], unit="ms"), pd.to_datetime(df.open_time.iloc[-1], unit="ms"))

if __name__ == "__main__":
    syms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    import os; os.makedirs("data", exist_ok=True)
    for s in syms:
        fetch(s, "2023-01", "2025-10", f"data/{s}_1h.csv")
