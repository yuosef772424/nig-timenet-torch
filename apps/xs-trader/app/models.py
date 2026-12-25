"""The register of the models. To add one: a function that gives every coin it knows a score (higher: rather bought) and one ``Model``
line in ``DAILY``. The page, the signal, the past test (buys, sells or both, any share of the coins), the comparison and
``./xs check`` take it from here; days already judged are judged by the new model alone. README, "إضافة نموذج"."""
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np

from . import engine as E
from . import many as N
from . import older as O
from .candles import BAR

SIDES = {"both": (1, -1), "buy": (1,), "sell": (-1,)}


@dataclass(frozen=True)
class Model:
    """Judges once a day, at 00:00 UTC. Its trades are entered at 04:00 and last five days or until the target."""
    name: str
    label: str
    about: str                                                     # shown under the name on the page
    learned: str                                                   # the last day it was trained on: before ``past.FIRST``
    judge: Callable[[E.Day], dict[str, float]]
    proof: Callable[[dict], tuple[float, float]]                   # ``check.npz`` -> the gap to the kept answers, the largest allowed


@dataclass(frozen=True)
class Timed:
    """Chooses its own moment: looks at every four-hour candle; its buys last ``span`` candles, without a target."""
    name: str
    label: str
    about: str
    learned: str
    coins: Callable[[], set[str]]                                  # the coins it needs
    look: Callable[[dict, int], tuple[list[dict], int]]            # candles, moment -> rows as ``older.timing`` makes them, width
    span: int
    file: str


# ---------------------------------------------------------------- the weights are read when first needed
master_net, many_net, older_net, risk_net = cache(E.load_model), cache(N.load), cache(O.load), cache(E.load_risk)


def known(day: E.Day, score: np.ndarray) -> dict[str, float]:
    return {day.coins[j]: float(score[j]) for j in np.flatnonzero(np.isfinite(score))}


def older(name: str) -> Callable[[E.Day], dict[str, float]]:
    return lambda day: O.judge(day.rows, day.end, BAR, older_net(), name)


def older_proof(name: str) -> Callable[[dict], tuple[float, float]]:
    def gap(z: dict) -> tuple[float, float]:
        nets = older_net()[0]
        return max(float(np.abs(O.forecast(z["old_x"], nets[k]) - y).max())
                   for k, y in zip(nets, z["old_y"], strict=True) if k.startswith(name)), 1e-5
    return gap


def net_proof(f, nets, x: str, y: str, most: float) -> Callable[[dict], tuple[float, float]]:
    return lambda z: (max(float(np.abs(f(z[x], w) - v).max()) for w, v in zip(nets()["nets"], z[y], strict=True)), most)


DAILY = {m.name: m for m in (
    Model("master", "MASTER", "يرتب كل العملات السائلة. الأقوى بين نماذج هذا التطبيق في الاختبار.", "2025-09-25",
          lambda day: known(day, E.master_scores(day, master_net())), net_proof(E.master, master_net, "x", "y", 1e-3)),
    Model("many", "MANY", "16 شبكة صغيرة تصوّت، وترى اليوم الأخير فقط. بمستوى MASTER على أربع سنوات، وأضعف منه على الأشهر الجديدة.",
          "2025-09-25", lambda day: known(day, N.scores(day, many_net())), net_proof(N.forecast, many_net, "many_x", "many_y", 1e-4)),
    Model("panel", "PANEL", "يعرف 86 عملة قديمة فقط، ودُرّب على توقع 8 ساعات.", "2025-12-14", older("panel"), older_proof("panel")),
    Model("ir", "IR", "يعرف 86 عملة قديمة فقط، ودُرّب على توقع 8 ساعات.", "2025-12-14", older("ir"), older_proof("ir")))}
ALL = "all"                                                        # whatever any of the daily models nominates, on one side
TIMED = {m.name: m for m in (
    Timed("panel8", "توقيت PANEL", "قاعدة PANEL الأصلية: يفحص كل 4 ساعات، ويشتري كل عملة تجاوز توقعها الحد، ويغلق بعد 8 ساعات بلا هدف.",
          "2025-12-14", lambda: set(older_net()[1]), lambda rows, t: O.timing(rows, t, BAR, older_net()), O.SPAN, "panel"),)}
NAMES = (*DAILY, ALL, *TIMED)


def sides(name: str) -> tuple[str, ...]:
    return tuple(SIDES) if name in DAILY else ("buy", "sell") if name == ALL else ("buy",)


def public() -> list[dict]:
    """The register as the page needs it, with what each choice did in the past (``model/records.json``)."""
    f = E.MODEL / "records.json"
    seen = json.loads(f.read_text()) if f.exists() else {}
    rest = {ALL: ("كل النماذج", "ما يرشحه أي نموذج من النماذج اليومية.")}
    return [{"name": n, "label": m.label if m else rest[n][0], "about": m.about if m else rest[n][1], "sides": sides(n),
             "timed": n in TIMED, "record": seen.get(n, {})} for n in NAMES for m in (DAILY.get(n) or TIMED.get(n),)]


# ---------------------------------------------------------------- one day
def missing(day: dict | None) -> list[str]:
    """The daily models that have not judged a kept day."""
    have = (day or {}).get("models")
    return [n for n in DAILY if not isinstance(have, list) or n not in have]


def judge(day: E.Day, kept: dict | None = None) -> dict:
    """``models`` and ``coins``: a row a coin with its place in each model's order (``at``: 0 the weakest, 1 the strongest) and what the
    sizes need. ``kept``: the same of an earlier version; only the models it lacks are run."""
    todo = missing(kept)
    rows = {r["coin"]: r | {"at": dict(r["at"])} for r in kept["coins"]} if kept and len(todo) < len(DAILY) else {}
    with E.silent():
        facts, at = day.facts(risk_net()), {c: j for j, c in enumerate(day.coins)}
        for n in todo:
            score = DAILY[n].judge(day)
            for i, c in enumerate(sorted(score, key=lambda c: (score[c], at[c]))):
                j = at[c]
                if c not in rows and np.isfinite(facts["atr"][j]) and np.isfinite(facts["close"][j]):
                    rows[c] = {"coin": c, "at": {}} | {k: float(v[j]) if np.isfinite(v[j]) else None for k, v in facts.items()}
                if c in rows:
                    rows[c]["at"][n] = round((i + .5) / len(score), 5)
    return {"models": list(DAILY), "coins": list(rows.values())}
