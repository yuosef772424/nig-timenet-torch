"""The register of the models. To add one: a function that gives every coin it knows a score (higher: rather bought) and one ``Model``
line in ``DAILY``. The page, the signal, the past test (buys, sells or both, any share of the coins), the comparison and
``./xs check`` take it from here; days already judged are judged by the new model alone, and a model whose files or ``rev`` have changed
is run again alone. README, "إضافة نموذج"."""
import hashlib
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
    files: tuple[str, ...]                                         # what it is made of, in ``model/``
    rev: int = 1                                                   # to be raised when its code gives other scores with the same files
    leans: bool = False                                            # chooses the split of a two-sided book itself: a coin's
                                                                   # answer is then [score, share of its nets that call it up]
    together: bool = True                                          # a part of ``ALL``
    caution: str = ""                                              # shown beside a past test of a model that leans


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
    back: int                                                      # the candles before a moment that it needs
    files: tuple[str, ...]
    rev: int = 1


# ---------------------------------------------------------------- the weights are read when first needed
master_net, many_net, older_net, risk_net = cache(E.load_model), cache(N.load), cache(O.load), cache(E.load_risk)
side_net = cache(E.load_side)


def known(day: E.Day, score: np.ndarray) -> dict[str, float]:
    return {day.coins[j]: float(score[j]) for j in np.flatnonzero(np.isfinite(score))}


def leaning(day: E.Day, score: np.ndarray, up: np.ndarray) -> dict[str, list[float]]:
    return {day.coins[j]: [float(score[j]), float(up[j])] for j in np.flatnonzero(np.isfinite(score))}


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
          lambda day: known(day, E.master_scores(day, master_net())), net_proof(E.master, master_net, "x", "y", 1e-3),
          ("weights.npz", "sealed.json")),
    Model("masterside", "MASTER اتجاه", "MASTER دُرّب على حركة العملة نفسها فيختار الاتجاه: في «شراء وبيع» تشتري أكثر إذا توقع صعودًا. "
          "تجربة ورقية لا للمال: أسوأ سلسلة خسارة له نحو أربعة أضعاف MASTER، ولم يعرف اتجاه السوق في 2021-2022.",
          "2025-09-25", lambda day: leaning(day, *E.master_lean(day, side_net())), net_proof(E.master, side_net, "side_x", "side_y", 1e-3),
          ("master_side.npz", "sealed.json"), leans=True, together=False,
          caution="على 2021-2022 التي لم يرها لم يعرف اتجاه السوق، وأسوأ سلسلة خسارة له أربعة إلى خمسة أضعاف التوزيع الثابت، "
                  "وبدون أفضل 5% من الأيام يزول تفوقه."),
    Model("many", "MANY", "16 شبكة تصوّت وتختار الاتجاه: في «شراء وبيع» تشتري أكثر إذا توقعت صعود عملات أكثر، وتبيع أكثر في العكس. "
          "تجربة ورقية لا للمال: ربحها المتوسط أعلى لكن أسوأ سلسلة خسارة لها نحو ثلاثة أضعاف، ولم تعرف اتجاه السوق في 2021-2022.",
          "2025-09-25", lambda day: leaning(day, *N.scores(day, many_net())), net_proof(N.forecast, many_net, "many_x", "many_y", 1e-4),
          ("many.npz", "sealed.json"), leans=True,
          caution="على 2021-2022 التي لم يرها خسر 0.34% للصفقة، ومعظم تفوقه من أيام قليلة."),
    Model("panel", "PANEL", "يعرف 86 عملة قديمة فقط، ودُرّب على توقع 8 ساعات.", "2025-12-14", older("panel"), older_proof("panel"),
          ("older.npz", "sealed.json")),
    Model("ir", "IR", "يعرف 86 عملة قديمة فقط، ودُرّب على توقع 8 ساعات.", "2025-12-14", older("ir"), older_proof("ir"),
          ("older.npz", "sealed.json")))}
ALL = "all"                                                        # whatever any of the daily models nominates, on one side
LEANS = tuple(n for n, m in DAILY.items() if m.leans)
TOGETHER = tuple(n for n, m in DAILY.items() if m.together)
TIMED = {m.name: m for m in (
    Timed("panel8", "توقيت PANEL", "قاعدة PANEL الأصلية: يفحص كل 4 ساعات، ويشتري كل عملة تجاوز توقعها الحد، ويغلق بعد 8 ساعات بلا هدف.",
          "2025-12-14", lambda: set(older_net()[1]), lambda rows, t: O.timing(rows, t, BAR, older_net()), O.SPAN, 144, ("older.npz",)),)}
NAMES = (*DAILY, ALL, *TIMED)
FACTS, FACT_FILES, FACT_REV = ("risk", "vol", "beta", "atr", "close"), ("up_shock.txt", "sealed.json"), 1


@cache
def digest(files: tuple[str, ...]) -> str:
    out = hashlib.sha256()
    for f in files:
        out.update((E.MODEL / f).read_bytes() if (E.MODEL / f).exists() else b"-")
    return out.hexdigest()[:12]


def version(kind: str) -> str:
    """Whose answers these are: other files or another ``rev``, another version."""
    m = DAILY.get(kind) or TIMED.get(kind)
    return f"{digest(m.files if m else FACT_FILES)}.{m.rev if m else FACT_REV}"


def sides(name: str) -> tuple[str, ...]:
    return tuple(SIDES) if name in DAILY else ("buy", "sell") if name == ALL else ("buy",)


def public() -> list[dict]:
    """The register as the page needs it, with what each choice did in the past (``model/records.json``)."""
    f = E.MODEL / "records.json"
    seen = json.loads(f.read_text()) if f.exists() else {}
    rest = {ALL: ("كل النماذج", "ما يرشحه أي من MASTER وMANY وPANEL وIR.")}
    return [{"name": n, "label": m.label if m else rest[n][0], "about": m.about if m else rest[n][1], "sides": sides(n),
             "timed": n in TIMED, "leans": n in LEANS, "apart": n in DAILY and n not in TOGETHER,
             "caution": m.caution if n in DAILY else "",
             "record": seen.get(n, {})} for n in NAMES for m in (DAILY.get(n) or TIMED.get(n),)]


# ---------------------------------------------------------------- one day
def ask(day: E.Day, kinds: list[str]) -> dict[str, dict]:
    """The raw answers of the named kinds: a model's score of each coin, or of ``facts`` the numbers in ``FACTS``."""
    with E.silent():
        out = {n: DAILY[n].judge(day) for n in kinds if n in DAILY}
        if "facts" in kinds:
            f = day.facts(risk_net())
            out["facts"] = {"coins": {c: [float(f[k][j]) if np.isfinite(f[k][j]) else None for k in FACTS]
                                      for j, c in enumerate(day.coins) if np.isfinite(f["atr"][j]) and np.isfinite(f["close"][j])}}
    return out


def rows(facts: dict[str, list], said: dict[str, dict]) -> list[dict]:
    """A row a coin with its place in each model's order (``at``: 0 the weakest, 1 the strongest), for a model that leans whether
    it calls the coin up (``up``, 0 to 1), and what the sizes need."""
    out: dict[str, dict] = {}
    for n, raw in said.items():
        leans = n in LEANS
        score = {c: v[0] for c, v in raw.items()} if leans else raw
        for i, c in enumerate(sorted(score, key=lambda c: (score[c], c))):
            if c in facts:
                row = out.setdefault(c, {"coin": c, "at": {}} | dict(zip(FACTS, facts[c], strict=True)))
                row["at"][n] = round((i + .5) / len(score), 5)
                if leans:
                    row.setdefault("up", {})[n] = raw[c][1]
    return list(out.values())
