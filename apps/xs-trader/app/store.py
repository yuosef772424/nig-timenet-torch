"""Everything the phone has fetched or computed, in one file and for good: ``data.db`` (SQLite, part of Python).

``candles``  every coin's four-hour candles, 30 days a piece. ``span``: from when to when a coin is whole, so that nothing is asked twice.
``fees``     the funding of all coins, a day a piece.
``answers``  what a model said at a moment, as it came out of it: the kind (the model's name, or ``facts``: what the sizes need) and the
             version (``models.version``: another weight file gives another version, and only that model is run again).
``tests``    past tests with their results. ``notes``: small things, such as the exchange's rules.

A write is whole or not there at all, also when the phone dies in the middle. The trades are not here (``state-MODE.json``)."""
import json
import sqlite3
import threading
import time
import zlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

BAR, DAY = 4 * 3600_000, 86400_000
PART, GONE, TESTS = 30 * DAY, 2 ** 62, 200                         # ``GONE``: the coin has stopped, there is no more to come
TABLES = """
create table if not exists candles(coin text, part integer, data blob, primary key(coin, part));
create table if not exists span(coin text primary key, a integer, b integer);
create table if not exists fees(day integer primary key, until integer, data blob);
create table if not exists answers(kind text, version text, t integer, data blob, primary key(kind, version, t));
create table if not exists tests(key text primary key, seen integer, about text, data blob);
create table if not exists notes(name text primary key, made integer, data blob);
"""


def pack(d) -> bytes:
    return zlib.compress(json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode(), 1)


def unpack(b: bytes):
    return json.loads(zlib.decompress(b))


def table(b: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(b), float).reshape(6, -1).T


class Store:
    def __init__(self, file: Path):
        self.file, self.lock, self.broken = file, threading.RLock(), ""
        try:
            self.db = self.open()
        except sqlite3.DatabaseError:                              # damaged: put aside, and everything is fetched again
            self.broken = f"{file.name}.broken-{int(time.time())}"
            file.replace(file.with_name(self.broken))
            for end in ("-wal", "-shm"):
                file.with_name(file.name + end).unlink(missing_ok=True)
            self.db = self.open()

    def open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.file, timeout=30, isolation_level=None, check_same_thread=False)
        try:
            db.execute("pragma journal_mode=wal")
            db.execute("pragma synchronous=normal")
            if db.execute("pragma quick_check(1)").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("damaged")
            db.executescript(TABLES)
        except sqlite3.DatabaseError:
            db.close()
            raise
        return db

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def settle(self) -> None:
        """Bring the log of the last writes into the file, after a large one."""
        self.all("pragma wal_checkpoint(truncate)")

    def all(self, sql: str, *args) -> list[tuple]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    @contextmanager
    def writing(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.db.execute("begin immediate")
            try:
                yield self.db
            except BaseException:
                self.db.execute("rollback")
                raise
            self.db.execute("commit")

    # ------------------------------------------------------------ candles
    def spans(self) -> dict[str, tuple[int, int]]:
        return {c: (a, b) for c, a, b in self.all("select coin, a, b from span")}

    def add(self, got: Iterable[tuple[str, np.ndarray, int, int]]) -> None:
        """Of each coin: rows (time, open, high, low, close, turnover) and from when to when they are all there is."""
        with self.writing() as db:
            for coin, rows, a, b in got:
                part = (rows[:, 0] // PART).astype(np.int64)
                for p in np.unique(part).tolist():
                    new = rows[part == p]
                    old = db.execute("select data from candles where coin=? and part=?", (coin, p)).fetchone()
                    if old:
                        new = np.concatenate([new, table(old[0])])
                        new = new[np.unique(new[:, 0], return_index=True)[1]]
                    db.execute("replace into candles values(?,?,?)", (coin, p, zlib.compress(new.T.tobytes(), 1)))
                have = db.execute("select a, b from span where coin=?", (coin,)).fetchone()
                if have and a <= have[1] and b >= have[0]:
                    a, b = min(a, have[0]), max(b, have[1])
                elif have:                                         # not next to what is known: whole is only the one or the other
                    a, b = have
                db.execute("replace into span values(?,?,?)", (coin, a, b))

    def reopen(self, coin: str) -> int:
        """A coin that had stopped trades again: from when on it is unknown."""
        a = self.all("select a from span where coin=?", coin)[0][0]
        last = self.all("select data from candles where coin=? order by part desc limit 1", coin)
        b = int(table(last[0][0])[-1, 0]) + BAR if last else a
        with self.writing() as db:
            db.execute("update span set b=? where coin=?", (b, coin))
        return b

    def candles(self, a: int, b: int, coins: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        """The kept candles that open from ``a`` on and before ``b``."""
        ends, out = (a // PART, (b - 1) // PART), {}
        if coins is None:
            got = self.all("select coin, data from candles where part between ? and ? order by coin, part", *ends)
        else:
            got = [r for c in sorted(coins) for r in
                   self.all("select coin, data from candles where coin=? and part between ? and ? order by part", c, *ends)]
        for c, d in got:
            out.setdefault(c, []).append(table(d))
        out = {c: np.concatenate(v) for c, v in out.items()}
        out = {c: r[np.searchsorted(r[:, 0], a):np.searchsorted(r[:, 0], b)] for c, r in out.items()}
        return {c: r for c, r in out.items() if len(r)}

    # ------------------------------------------------------------ funding
    def fees_until(self) -> dict[int, int]:
        return dict(self.all("select day, until from fees"))

    def add_fees(self, got: Iterable[tuple[int, int, dict[str, list]]]) -> None:
        """Of each day: the moment up to which it is known, and every coin's payments as [time, rate]."""
        with self.writing() as db:
            db.executemany("replace into fees values(?,?,?)", [(d, u, pack(v)) for d, u, v in got])

    def fees(self, a: int, b: int) -> dict[str, list]:
        out: dict[str, list] = {}
        for (d,) in self.all("select data from fees where day>=? and day<? order by day", a // DAY * DAY, b):
            for c, v in unpack(d).items():
                out.setdefault(c, []).extend(x for x in v if a <= x[0] < b)
        return out

    # ------------------------------------------------------------ what the models said
    def times(self, kind: str, version: str, a: int = 0, b: int = GONE) -> set[int]:
        return {t for (t,) in self.all("select t from answers where kind=? and version=? and t between ? and ?", kind, version, a, b)}

    def answer(self, kind: str, version: str, t: int):
        got = self.all("select data from answers where kind=? and version=? and t=?", kind, version, t)
        return unpack(got[0][0]) if got else None

    def last(self, kind: str, version: str) -> int:
        return self.all("select max(t) from answers where kind=? and version=?", kind, version)[0][0] or 0

    def keep(self, t: int, got: dict[tuple[str, str], object]) -> None:
        """All answers of one moment: (kind, version) -> what was said."""
        with self.writing() as db:
            db.executemany("replace into answers values(?,?,?,?)", [(k, v, t, pack(d)) for (k, v), d in got.items()])

    # ------------------------------------------------------------ past tests and small things
    def test(self, key: str = "") -> dict | None:
        """A kept test, or the one looked at last."""
        got = self.all("select data from tests where key=?", key) if key else self.all("select data from tests order by seen desc limit 1")
        return unpack(got[0][0]) if got else None

    def tests(self) -> list[dict]:
        return [{"key": k} | json.loads(a) for k, a in self.all("select key, about from tests order by seen desc")]

    def seen(self, key: str) -> None:
        with self.writing() as db:
            db.execute("update tests set seen=(select max(seen) from tests)+1 where key=?", (key,))

    def keep_test(self, key: str, about: dict, d: dict) -> None:
        with self.writing() as db:
            db.execute("replace into tests values(?,(select coalesce(max(seen),0)+1 from tests),?,?)",
                       (key, json.dumps(about, ensure_ascii=False), pack(d)))
            db.execute("delete from tests where key not in (select key from tests order by seen desc limit ?)", (TESTS,))

    def note(self, name: str) -> tuple[int, object]:
        got = self.all("select made, data from notes where name=?", name)
        return (got[0][0], unpack(got[0][1])) if got else (0, None)

    def keep_note(self, name: str, d, made: int) -> None:
        with self.writing() as db:
            db.execute("replace into notes values(?,?,?)", (name, made, pack(d)))

    def about(self) -> dict:
        """What is kept, for the settings page."""
        coins, since, until = self.all("select count(*), min(a), max(case when b<? then b end) from span", GONE)[0]
        size = sum(f.stat().st_size for f in self.file.parent.glob(self.file.name + "*") if "broken" not in f.name)
        return {"coins": coins, "since": since, "until": until, "size": size, "tests": self.all("select count(*) from tests")[0][0],
                "days": self.all("select count(distinct t) from answers where kind='facts'")[0][0]}
