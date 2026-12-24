"""The pictures of the 8 h battery for the owner (Arabic labels). ``python chart.py BATTERY_FOLDER OUT_FOLDER``"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_charts as C  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
CHECKS = {"1": "فترة الثقة فوق الصفر", "2": "رابح في نصفي الفترة", "3": "11 ربعًا رابحًا من 16 على الأقل", "4": "يتحمل رسومًا إضافية 0.02% لكل جانب",
          "5": "يحتفظ بنصف الربح مع تأخر 4 ساعات", "6": "يربح دون أفضل 10 أيام", "7": "يربح دون أفضل 10 عملات", "8": "يربح في كل ثلث سيولة",
          "9": "أعلى من 99% من العشوائي", "10": "يبقى ربح بعد عزل القواعد البسيطة", "11": "يربح بالإعدادات المجاورة", "13": "شارب المصحح لعدد المحاولات",
          "14": "أكبر هبوط 15% أو أقل", "15": "90% من السنوات المتحركة رابحة"}


def title(a, s: str) -> None:
    a.set_title(C.ar(s), fontsize=11.5, color=C.INK, loc="right", pad=12)


def bars(a, x, v, color, width, dec=2) -> None:
    a.bar(x, v, width=width, color=color)
    pad = 0.006
    for i, y in zip(x, v, strict=True):
        a.text(i, y + (pad if y >= 0 else -pad), f"{y:+.{dec}f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=9, color=C.INK)


def main() -> None:
    r, d = json.load(open(f"{sys.argv[1]}/battery.json")), pd.read_parquet(f"{sys.argv[1]}/daily.parquet")
    b = r["books"]
    fig, ax = C.sheet("نموذج 8 ساعات الجديد: برسوم صفر وبرسوم 0.16%",
                      "بيانات 4 ساعات، من يوليو 2022 إلى يونيو 2026، بعد التمويل، بذرة واحدة. الرسوم للصفقة كاملة: فتح وإغلاق", 2, 2, size=(13, 9.4))
    fig.subplots_adjust(top=0.82, bottom=0.07, left=0.06, right=0.96, hspace=0.42, wspace=0.16)
    a = ax[0, 1]
    for k, c, n in (("8 h, fee 0", BLUE, "النموذج، رسوم 0"), ("8 h, fee 0.16 %", ORANGE, "النموذج، رسوم 0.16%"),
                    ("daily MASTER, fee 0.16 %", GREY, "MASTER اليومي، رسوم 0.16%")):
        a.plot(d.index, (1 + d[k]).cumprod() * 100, color=c, lw=2, label=C.ar(n))
    a.set_yscale("log")
    a.set_yticks([10, 25, 50, 100, 200, 400], ["10", "25", "50", "100", "200", "400"])
    a.minorticks_off()
    title(a, "نمو 100 دولار")
    a.legend(frameon=False, loc="lower left", fontsize=10)
    late = b["8 h, fee 0"]["late"]
    name = {"at the decision": "لحظة القرار", "first 15 min": "خلال أول\n15 دقيقة", "first hour": "خلال أول\nساعة", "1 h late": "بعد ساعة", "4 h late": "بعد 4\nساعات"}
    a, keys = ax[0, 0], [k for k in name if k in late]
    for off, f, c, n in ((-0.2, "0", BLUE, "رسوم 0"), (0.2, "0.16 %", ORANGE, "رسوم 0.16%")):
        bars(a, np.arange(len(keys)) + off, [b[f"8 h, fee {f}"]["late"][k] for k in keys], c, 0.38)
        a.plot([], [], color=c, lw=7, label=C.ar(n))
    a.axhline(0, color=C.SOFT, lw=1)
    a.set_xticks(range(len(keys)), ["\n".join(C.ar(p) for p in name[k].split("\n")) for k in keys])
    a.set_yticks([])
    a.grid(visible=False)
    a.margins(y=0.18)
    title(a, "الربح اليومي % حسب سعر التنفيذ")
    a.legend(frameon=False, loc="lower left", fontsize=10, ncols=2)
    a, p = ax[1, 1], r["parts"]
    fee = np.linspace(0, 0.2, 50)
    for k, c, n in (("8 h", BLUE, "تغيير كامل كل 8 ساعات"), ("band", C.GOOD, "تغيير أقل (band)")):
        a.plot(fee, p[k]["gross"] + p[k]["fund"] - fee / 2 * p[k]["turnover"], color=c, lw=2, label=C.ar(n))
    m = {f: r["master"][f"daily MASTER, fee {f}"]["four years"]["net"] for f in ("0", "0.16 %")}
    a.plot(fee, m["0"] + (m["0.16 %"] - m["0"]) / 0.16 * fee, color=GREY, lw=2, label=C.ar("MASTER اليومي"))
    a.axhline(0, color=C.SOFT, lw=1)
    a.set_xlabel(C.ar("رسوم الصفقة كاملة %"), color=C.SOFT)
    title(a, "الربح اليومي % مع كل مستوى رسوم")
    a.legend(frameon=False, loc="lower left", fontsize=10)
    a, q = ax[1, 0], r["order"]["deciles"]
    v = [q[str(k)] for k in range(1, 11)]
    a.bar(range(1, 11), v, width=0.7, color=[C.GOOD if x > 0 else C.BAD for x in v])
    a.axhline(0, color=C.SOFT, lw=1)
    a.set_xticks([1, 10], [C.ar("أسوأ 10% (بيع)"), C.ar("أفضل 10% (شراء)")])
    title(a, "عائد 8 ساعات % فوق متوسط السوق، حسب ترتيب النموذج")
    fig.savefig(f"{sys.argv[2]}/15_h8_battery.png", dpi=160)

    cols = ("8 h, fee 0", "8 h, fee 0.16 %", "band, fee 0", "band, fee 0.16 %")
    fig, ax = C.sheet("فحوص البطارية لنموذج 8 ساعات", "14 فحصًا. فحص «كل بذرة رابحة» غير ممكن لأن النموذج دُرّب ببذرة واحدة", size=(12, 8))
    a = ax[0, 0]
    fig.subplots_adjust(top=0.78, bottom=0.04, left=0.04, right=0.97)
    a.axis("off")
    a.set_xlim(0, 10)
    a.set_ylim(14.6, -1.2)
    for j, (k, n) in enumerate(zip(cols, ("كامل، رسوم 0", "كامل، رسوم 0.16%", "band، رسوم 0", "band، رسوم 0.16%"), strict=True)):
        x = 5.0 - j * 1.45
        a.text(x, -0.75, C.ar(n), ha="center", fontsize=10.5, color=C.INK, weight="bold")
        for i, ok in enumerate(b[k]["checks"].values()):
            a.text(x, i, C.ar("نجح" if ok else "فشل"), ha="center", va="center", fontsize=11, color=C.GOOD if ok else C.BAD, weight="bold")
        a.text(x, 14.1, f"{b[k]['passed']} / 14", ha="center", va="center", fontsize=12, color=C.INK, weight="bold")
    for i, k in enumerate(b[cols[0]]["checks"]):
        a.text(10, i, C.ar(CHECKS[k.split()[0]]), ha="right", va="center", fontsize=11, color=C.INK)
        a.axhline(i + 0.5, color=C.GRID, lw=0.8)
    a.text(10, 14.1, C.ar("المجموع"), ha="right", va="center", fontsize=12, color=C.INK, weight="bold")
    fig.savefig(f"{sys.argv[2]}/16_h8_checks.png", dpi=160)


if __name__ == "__main__":
    main()
