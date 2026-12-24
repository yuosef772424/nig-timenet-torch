"""The pictures of battery v2 for the owner (Arabic labels).
``python lab/xs/xs_charts.py BATTERY_FOLDER OUT``: reads battery.json and daily.parquet of ``xs_battery.py``, writes numbered PNG files. Needs arabic-reshaper and python-bidi."""

import json
import re
import sys
from pathlib import Path

import arabic_reshaper
import matplotlib
import numpy as np
import pandas as pd
from bidi.algorithm import get_display

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, SOFT, GRID, REST = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
COLOR = {"MASTER": "#257de0", "OURS6": "#f47230", "HALF": "#00b894"}
NAME = {"MASTER": "MASTER", "OURS6": "نموذجنا (6 بذور)", "HALF": "نصف ونصف", "NOCOINS": "NOCOINS", "OWNMSE": "OWNMSE"}
SHAPES = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11)
GOOD, BAD = "#008a17", "#d03b3b"
CHECKS = (
    "فترة الثقة فوق الصفر",
    "رابح في نصفي الفترة",
    "11 ربعًا رابحًا من 16 على الأقل",
    "يربح بتكلفة 0.15%",
    "يحتفظ بنصف الربح مع تأخر يوم",
    "يربح دون أفضل 10 أيام",
    "يربح دون أفضل 10 عملات",
    "يربح في كل ثلث سيولة",
    "أعلى من 99% من العشوائي",
    "يبقى ربح بعد عزل القواعد البسيطة",
    "يربح بالإعدادات المجاورة",
    "كل بذرة رابحة وحدها",
    "شارب المصحح لعدد المحاولات",
    "أكبر هبوط 15% أو أقل",
    "90% من السنوات المتحركة رابحة",
)
#: read once on 2026-12-23, docs/results/masterens-exam-001.md: net, CI90
EXAM = {
    "عملات مختومة لم يرها، 4 سنوات": (0.010, -0.017, 0.038),
    "أيام جديدة: يوليو إلى نوفمبر 2026": (0.059, -0.023, 0.159),
}


def ar(s: str) -> str:
    """matplotlib shapes and orders Arabic itself from 3.11 on; an older one needs it done here."""
    if not SHAPES:
        return get_display(arabic_reshaper.reshape(s), base_dir="R")
    return "\u200f" + re.sub(r"[+-]\d[\d.]*", "\u200e\\g<0>\u200e", s)  # right to left, a number keeps its sign


def sheet(title: str, sub: str, rows: int = 1, cols: int = 1, size=(11, 6.2), **kw):
    fig, ax = plt.subplots(rows, cols, figsize=size, squeeze=False, **kw)
    fig.subplots_adjust(top=0.83, bottom=0.11, left=0.08, right=0.96, wspace=0.16, hspace=0.3)
    fig.text(0.96, 0.945, ar(title), ha="right", fontsize=16, color=INK, weight="bold")
    fig.text(0.96, 0.893, ar(sub), ha="right", fontsize=10.5, color=SOFT)
    for a in ax.flat:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(REST)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=SOFT, length=0, labelsize=9.5)
    return fig, ax


def end(a, x, y, text, dy=0, **kw):
    a.annotate(ar(text), (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=10, color=INK, **kw)


def money(d, r):
    fig, ax = sheet(
        "الربح التراكمي بعد التكلفة والتمويل",
        "مجموع % من رأس المال، دون إعادة استثمار. الشريط الرمادي: 90% من 200 إشارة عشوائية",
    )
    a = ax[0, 0]
    a.fill_between(d.index, d["random|05"] * 100, d["random|95"] * 100, color="#e9e9e9", lw=0)
    for k in COLOR:
        c = d[k].cumsum() * 100
        a.plot(c.index, c, color=COLOR[k], lw=2, label=ar(NAME[k]))
    top = sorted(((d[k].sum() * 100, k) for k in COLOR), reverse=True)
    for i, (v, k) in enumerate(top):
        a.plot(d.index[-1], v, "o", color=COLOR[k], ms=7, mec="white", mew=1.5)
        end(a, d.index[-1], top[1][0] + (1 - i) * 7, f"{NAME[k]}  {v:.0f}%")
    end(a, d.index[-1], d["random|50"].iloc[-1] * 100, "عشوائي (الوسيط)")
    a.axvline(pd.Timestamp("2024-07-01"), color=REST, lw=1, ls=(0, (4, 4)))
    a.axhline(0, color=REST, lw=1)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    fig.subplots_adjust(right=0.83)
    return fig


def fall(d, r):
    fig, ax = sheet(
        "الهبوط من آخر قمة",
        "% من رأس المال. كلما كان أعمق وأطول كان الاحتفاظ بالنموذج أصعب",
        3,
        1,
        (11, 7.4),
        sharex=True,
        sharey=True,
    )
    for a, k in zip(ax[:, 0], COLOR, strict=True):
        eq = (1 + d[k]).cumprod()
        f = (eq / eq.cummax().clip(lower=1) - 1) * 100
        a.fill_between(f.index, f, 0, color=COLOR[k], alpha=0.25, lw=0)
        a.plot(f.index, f, color=COLOR[k], lw=1.4)
        a.plot(f.idxmin(), f.min(), "o", color=COLOR[k], ms=7, mec="white", mew=1.5)
        a.annotate(
            f"{f.min():.1f}%", (f.idxmin(), f.min()), xytext=(9, 0), textcoords="offset points", va="center", color=INK
        )
        days = r["models"][k]["days_view"]["longest_under_water"]
        a.set_title(ar(f"{NAME[k]}: أطول مدة تحت القمة {days} يومًا"), loc="right", fontsize=11, color=INK)
    return fig


def quarters(d, r):
    fig, ax = sheet("ربح كل ربع سنة", "% من رأس المال بعد التكلفة. الأرباع الخاسرة مكتوبة")
    a, q = ax[0, 0], {k: pd.Series(r["models"][k]["quarters"]) for k in ("MASTER", "OURS6")}
    x = np.arange(16)
    for i, (k, v) in enumerate(q.items()):
        a.bar(x + (i - 0.5) * 0.4, v, 0.36, color=COLOR[k], label=ar(NAME[k]))
        for j, y in enumerate(v):
            if y < 0:
                a.text(j + (i - 0.5) * 0.4, y - 0.3, f"{y:.1f}", ha="center", va="top", fontsize=8, color=INK)
    a.set_xticks(x, [f"{s[2:4]} Q{s[-1]}" for s in q["MASTER"].index])
    a.axhline(0, color=SOFT, lw=1)
    a.set_ylim(min(v.min() for v in q.values()) - 2, None)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    return fig


def deciles(d, r):
    fig, ax = sheet(
        "هل يرتب النموذج العملات فعلًا؟",
        "متوسط عائد 5 أيام فوق السلة حسب عُشر الدرجة: 1 = يتوقع هبوطها، 10 = يتوقع صعودها",
        1,
        2,
        sharey=True,
    )
    for a, k in zip(ax[0], ("MASTER", "OURS6"), strict=True):
        v = [x[0] for x in r["models"][k]["order"]["deciles"].values()]
        a.bar(range(1, 11), v, 0.78, color=[COLOR[k] if i in (0, 9) else REST for i in range(10)])
        for i in (0, 9):
            a.text(
                i + 1,
                v[i] + np.sign(v[i]) * 0.02,
                f"{v[i]:+.2f}%",
                ha="center",
                va="bottom" if v[i] > 0 else "top",
                fontsize=10,
                color=INK,
            )
        a.axhline(0, color=SOFT, lw=1)
        a.set_xticks(range(1, 11))
        a.set_title(ar(f"{NAME[k]} (الملوّن هو ما يُتداول)"), loc="right", fontsize=11, color=INK)
        a.set_xlabel(ar("عُشر الدرجة"), color=SOFT)
    return fig


def luck(d, r):
    fig, ax = sheet(
        "هل هو الحظ؟ مقارنة بـ 200 إشارة عشوائية",
        "صافي الربح اليومي، % من رأس المال، بالدفتر نفسه والتكلفة نفسها ودوران مماثل",
    )
    a, v = ax[0, 0], np.array(r["random"]["net"])
    n, _, _ = a.hist(v, 26, color=REST, rwidth=0.92)
    a.text(v.mean(), n.max() * 1.04, ar("إشارات عشوائية"), ha="center", color=INK, fontsize=10.5)
    for i, k in enumerate(sorted(COLOR, key=lambda k: r["models"][k]["spans"]["four years"]["net"])):
        x = r["models"][k]["spans"]["four years"]["net"]
        a.axvline(x, 0, 0.55 + 0.13 * i, color=COLOR[k], lw=2)
        a.text(
            0.0555, n.max() * 1.12 * (0.53 + 0.13 * i), ar(f"{NAME[k]}  {x:+.3f}"), color=INK, fontsize=10, va="center"
        )
    a.axvline(0, color=SOFT, lw=1, ls=(0, (4, 4)))
    a.set_ylim(0, n.max() * 1.12)
    a.set_xlim(v.min() - 0.005, 0.08)
    a.set_ylabel(ar("عدد الإشارات"), color=SOFT)
    return fig


def cost(d, r):
    fig, ax = sheet("كم يتحمل الربح من التكلفة والتأخير؟", "صافي الربح اليومي، % من رأس المال", 1, 2, sharey=True)
    for a, key, label in ((ax[0, 0], "cost", "التكلفة لكل جانب %"), (ax[0, 1], "late", "أيام التأخر في الدخول")):
        for k in COLOR:
            v = r["models"][k][key]
            a.plot(
                [float(x) for x in v],
                list(v.values()),
                color=COLOR[k],
                lw=2,
                marker="o",
                ms=6,
                mec="white",
                label=ar(NAME[k]),
            )
        a.axhline(0, color=SOFT, lw=1)
        a.set_xlabel(ar(label), color=SOFT)
    a = ax[0, 0]
    a.axvline(0.08, color=REST, lw=1, ls=(0, (4, 4)))
    a.text(0.085, 0.075, ar("التكلفة المحسوبة 0.08"), fontsize=9.5, color=SOFT)
    b = [r["models"][k]["break_even"] for k in COLOR]
    a.text(0.4, 0.045, ar(f"نقطة التعادل: {min(b):.2f} إلى {max(b):.2f}%"), ha="right", fontsize=10, color=INK)
    ax[0, 1].legend(frameon=False, loc="upper right", fontsize=10)
    return fig


def grid(d, r):
    fig, ax = sheet(
        "هل الإعداد المختار قمة وحيدة أم هضبة؟",
        "صافي الربح اليومي لكل حصة ومدة احتفاظ. الإطار = المستخدم. الهضبة علامة جيدة",
        1,
        2,
    )
    blue = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#8fbdf0", "#257de0", "#123f73"])
    for a, k in zip(ax[0], ("MASTER", "OURS6"), strict=True):
        g = r["models"][k]["grid"]
        s, h = sorted({x.split("|")[0] for x in g}), sorted({int(x.split("|")[1]) for x in g})
        z = np.array([[g[f"{i}|{j}"] for j in h] for i in s])
        a.imshow(z, cmap=blue, vmin=0, vmax=0.075, aspect="auto")
        for i in range(len(s)):
            for j in range(len(h)):
                a.text(
                    j,
                    i,
                    f"{z[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color="white" if z[i, j] > 0.036 else INK,
                    fontsize=10,
                )
        a.add_patch(plt.Rectangle((h.index(5) - 0.48, s.index("0.10") - 0.48), 0.96, 0.96, fill=False, ec=INK, lw=2))
        a.set_xticks(range(len(h)), h)
        a.set_yticks(range(len(s)), [f"{float(x):.0%}" for x in s])
        a.set_xlabel(ar("أيام الاحتفاظ"), color=SOFT)
        a.set_ylabel(ar("الحصة لكل جانب"), color=SOFT)
        a.set_title(ar(NAME[k]), loc="right", fontsize=11, color=INK)
        a.grid(False)
        a.spines["bottom"].set_visible(False)
    return fig


def checks(d, r):
    names = [k for k in ("HALF", "NOCOINS", "MASTER", "OURS6", "OWNMSE")]
    fig, ax = sheet(
        "بطاقة الفحص: 15 اختبارًا لكل نموذج",
        "القواعد كُتبت قبل رؤية النتائج. أيام هذه الفترة قُرئت مرات كثيرة، فالنجاح هنا ليس إثباتًا للمستقبل",
        size=(11, 8),
    )
    a = ax[0, 0]
    for j, k in enumerate(names):
        for i, ok in enumerate(r["models"][k]["checks"].values()):
            a.scatter(j, i, s=330, color="#e3f2e5" if ok else BAD, lw=0)
            a.text(
                j,
                i,
                "✓" if ok else "✗",
                ha="center",
                va="center",
                fontsize=13,
                color=GOOD if ok else "white",
                weight="bold",
            )
        a.text(j, -1.35, ar(NAME[k]), ha="center", fontsize=10.5, color=INK, weight="bold")
        a.text(j, 15.1, f"{r['models'][k]['passed']} / 15", ha="center", fontsize=12, color=INK, weight="bold")
    for i, c in enumerate(CHECKS):
        a.text(8.2, i, ar(f"{i + 1}. {c}"), ha="right", va="center", fontsize=10.5, color=INK)
    a.set_xlim(-0.6, 8.3)
    a.set_ylim(15.6, -1.9)
    a.axis("off")
    fig.subplots_adjust(top=0.87, bottom=0.03, left=0.03)
    return fig


def legs(d, r):
    fig, ax = sheet(
        "من أين يأتي الربح: الشراء أم البيع؟",
        "ربح كل جانب فوق السلة قبل التكلفة، مجموع % من رأس المال في السنة. 2022 و2026 نصف سنة",
        1,
        2,
        sharey=True,
    )
    for a, k in zip(ax[0], ("MASTER", "OURS6"), strict=True):
        v = r["models"][k]["legs"]
        y = list(v["long"]["by_year"])
        for i, (leg, c, n) in enumerate((("long", "#257de0", "شراء"), ("short", "#f47230", "بيع"))):
            z = [v[leg]["by_year"][t] for t in y]
            a.bar(np.arange(len(y)) + (i - 0.5) * 0.4, z, 0.36, color=c, label=ar(n))
            for j, s in enumerate(z):
                a.text(
                    j + (i - 0.5) * 0.4,
                    s + (0.3 if s >= 0 else -0.3),
                    f"{s:.0f}",
                    ha="center",
                    va="bottom" if s >= 0 else "top",
                    fontsize=9,
                    color=INK,
                )
        a.set_xticks(range(len(y)), y)
        a.axhline(0, color=SOFT, lw=1)
        a.set_title(ar(NAME[k]), loc="right", fontsize=11, color=INK)
    ax[0, 0].legend(frameon=False, loc="upper left", fontsize=10)
    return fig


def coins(d, r):
    fig, ax = sheet(
        "MASTER: أكثر العملات ربحًا وخسارة", "مجموع % من رأس المال في أربع سنوات قبل عمولة التداول", 1, 2, (11, 6.4)
    )
    fig.subplots_adjust(wspace=0.34)
    c = r["models"]["MASTER"]["coins"]
    for a, key, color, name in ((ax[0, 0], "worst", BAD, "الأسوأ"), (ax[0, 1], "best", "#257de0", "الأفضل")):
        v = pd.Series(c[key])[::-1]
        a.barh([x.removesuffix("USDT") for x in v.index], v, 0.7, color=color)
        for i, x in enumerate(v):
            a.text(x, i, f" {x:+.1f} ", va="center", ha="left" if x > 0 else "right", fontsize=9.5, color=INK)
        a.set_title(ar(name), loc="right", fontsize=11, color=INK)
        a.grid(False)
        a.set_xticks([])
        a.spines["bottom"].set_visible(False)
        a.set_xlim(*((v.min() * 1.2, 0) if key == "worst" else (0, v.max() * 1.2)))
    fig.text(
        0.96,
        0.03,
        ar(
            f"المجموع {c['sum']:.0f}% على {c['traded']} عملة. "
            f"بعد التكلفة ودون أفضل عشر عملات يبقى {c['without_best_10']:.0f}%"
        ),
        ha="right",
        fontsize=10.5,
        color=INK,
    )
    fig.subplots_adjust(bottom=0.09, left=0.11)
    return fig


def doubt(d, r):
    fig, ax = sheet(
        "MASTER: الأيام المقروءة مقابل ما لم يره",
        "صافي الربح اليومي، % من رأس المال، مع فترة ثقة 90%. البرتقالي = الامتحان على بيانات لم تُستخدم في الاختيار",
    )
    s = r["models"]["MASTER"]["spans"]
    rows = {
        "من 2022 إلى 2024 (مقروءة)": s["2022-24"],
        "من 2024 إلى 2026 (مقروءة)": s["2024-26"],
        "أربع سنوات (مقروءة)": s["four years"],
    }
    rows = {k: (v["net"], v["lo"], v["hi"]) for k, v in rows.items()} | EXAM
    a = ax[0, 0]
    for i, (k, (m, lo, hi)) in enumerate(rows.items()):
        c = "#f47230" if k in EXAM else "#257de0"
        a.plot([lo, hi], [i, i], color=c, lw=3, solid_capstyle="round")
        a.plot(m, i, "o", color=c, ms=11, mec="white", mew=2)
        a.text(m, i - 0.24, f"{m:+.3f}", ha="center", fontsize=10.5, color=INK)
    a.axvline(0, color=SOFT, lw=1)
    a.set_yticks(range(len(rows)), [ar(k) for k in rows])
    a.tick_params(axis="y", labelsize=10.5, colors=INK)
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=GRID)
    fig.subplots_adjust(left=0.27)
    return fig


PAGES = (
    ("01_cumulative_profit", money),
    ("02_checks", checks),
    ("03_seen_vs_unseen", doubt),
    ("04_drawdown", fall),
    ("05_quarters", quarters),
    ("06_deciles", deciles),
    ("07_luck", luck),
    ("08_cost_and_delay", cost),
    ("09_settings", grid),
    ("10_long_short", legs),
    ("11_coins", coins),
)


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False, "figure.facecolor": "white"})
    r, d = json.loads((src / "battery.json").read_text(encoding="utf-8")), pd.read_parquet(src / "daily.parquet")
    for name, draw in PAGES:
        fig = draw(d, r)
        fig.savefig(out / f"{name}.png", dpi=170)
        plt.close(fig)
        print(name, flush=True)


if __name__ == "__main__":
    main()
