"""Takes over, once, what versions before ``store.py`` kept in separate files, so that an update fetches and computes nothing again. A file
is removed only after everything in it is in the store."""
import json
import sqlite3
import zipfile
import zlib
from pathlib import Path

import numpy as np

from . import models as M
from .store import BAR, DAY, Store

FILES = ("candles.npz", "panel-candles.npz", "past/candles.npz", "past/panel-candles.npz", "past/funding.npz")


def adopt(store: Store, home: Path) -> None:
    past = home / "past"
    days = sorted(past.glob("day-*.json")) + sorted(home.glob("signal-*.json"))
    looks, last = sorted(past.glob("panel-20*.json")), [f for f in (past / "result.json",) if f.exists()]
    files = [f for f in (home / n for n in FILES) if f.exists()]
    if not (files or days or looks or last):
        return
    print("نقل البيانات المحفوظة إلى المخزن الجديد (مرة واحدة)…", flush=True)
    bad: list[str] = []
    for f, take in [*((f, funding if f.name == "funding.npz" else candles) for f in files), *((f, day) for f in days),
                    *((f, look) for f in looks), *((f, test) for f in last)]:
        try:
            take(store, f)
        except (OSError, ValueError, KeyError, EOFError, TypeError, IndexError, zipfile.BadZipFile, zlib.error):
            bad.append(f.name)                                     # cut or of a far older version: worth nothing
        except sqlite3.Error as e:                                 # no room, most likely: the files stay for the next start
            return print(f"  لم يكتمل النقل ({e}). ستُعاد المحاولة عند التشغيل القادم", flush=True)
        f.unlink()
    (home / "panel.json").unlink(missing_ok=True)
    store.settle()
    print(f"تم. ملفات قديمة لا تصلح: {len(bad)}، وسيُجهَّز بديلها عند الحاجة" if bad else "تم", flush=True)
    if past.exists() and not any(past.iterdir()):
        past.rmdir()


def candles(store: Store, file: Path) -> None:
    with np.load(file) as z:
        rows, at = z["rows"], np.r_[0, np.cumsum(z["size"])]
        got = {str(c): rows[a:b] for c, a, b in zip(z["coins"], at[:-1], at[1:], strict=True) if b > a}
        since = int(z["since"]) if "since" in z else min(int(r[0, 0]) for r in got.values())
    store.add((c, r, since, int(r[-1, 0]) + BAR) for c, r in got.items())


def funding(store: Store, file: Path) -> None:
    with np.load(file) as z:
        out: dict[int, dict] = {int(d): {} for d in z["days"]}
        for c, t, v in zip(z["coin"].tolist(), z["t"].tolist(), z["rate"].tolist(), strict=True):
            if t // DAY * DAY in out:
                out[t // DAY * DAY].setdefault(c, []).append([t, v])
    store.add_fees((d, d + DAY, v) for d, v in out.items())


def day(store: Store, file: Path) -> None:
    """These files hold each coin's place in a model's order in place of the score: the order is the same."""
    d = json.loads(file.read_text())
    if not isinstance(d["models"], list):
        return
    t = int(np.datetime64(d["day"], "ms").astype(np.int64))
    said = {n: {r["coin"]: r["at"][n] for r in d["coins"] if n in r["at"]}
            for n in d["models"] if n in M.DAILY and n not in M.LEANS}           # an old file holds the old MANY, not one that leans
    facts = {r["coin"]: [r[k] for k in M.FACTS] for r in d["coins"]}
    if t not in store.times("facts", M.version("facts"), t, t):
        store.keep(t, {("facts", M.version("facts")): {"made": d.get("made", t), "missing": d.get("missing", 0), "coins": facts}}
                   | {(n, M.version(n)): v for n, v in said.items()})


def look(store: Store, file: Path) -> None:
    name = next(n for n, m in M.TIMED.items() if m.name == "panel8")
    for s in json.loads(file.read_text()):
        store.keep(s["start"], {(name, M.version(name)): {"made": s["start"], "missing": 0, "wide": 0, "coins": s["coins"]}})


def test(store: Store, file: Path) -> None:
    r = json.loads(file.read_text())
    if "side" in r and "whole" in r:
        store.keep_test("before", {k: r[k] for k in ("first", "last", "model", "side", "share", "capital", "net")}, r | {"key": "before"})
