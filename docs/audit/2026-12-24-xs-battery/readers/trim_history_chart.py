"""The picture of ``trim_history.py`` for the owner (Arabic labels). ``python trim_history_chart.py FOLDER OUT.png`` from the
checkout's root; the wide models' numbers come from ``trim_wide.txt`` and ``trim_days_wide.txt``."""
import sys

import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_charts as C  # noqa: E402

LONG = "شراء فقط"
ROWS = {  # row of the csv: (name, date, group)
    "1 panel-001, neutral": "panel-001 (99 يومًا)", "2 panel walk-forward, neutral": "panel على 7 فترات، شراء وبيع",
    "2 panel walk-forward, long": f"panel على 7 فترات، {LONG}", "3 GRU one coin (R), long": f"GRU لكل عملة، {LONG}",
    "4 IR, long": f"IR، {LONG}", "5 V1 residual + market, long": f"V1، {LONG}", "7 W2, base book": "W2",
    "8 Y365, split book": "Y365", "9 e8 (eight seeds), E5": "Y365 بثماني بذور", "10 WD, E5": "WD (نسخة الإنتاج)",
    "10 WD on 2026-06-24..09-25": "WD على أيام جديدة، يونيو إلى سبتمبر", "10 production, sealed 2026-10..12":
    "WD على أيام جديدة، أكتوبر إلى ديسمبر", "11 centred GQA (RW control)": "GQA الموسّط", "12 DIRECT depth 2": "DIRECT"}
#: all, cut, its CI90, the random mean after the cut
WIDE = {"DIRECTW (سنتان)": (-0.006, 0.003, -0.034, 0.042, -0.021), "DIRECT158": (0.020, 0.035, 0.005, 0.062, -0.020),
        "OWNMSE": (0.031, 0.038, 0.010, 0.065, -0.020), "نموذجنا (6 بذور)": (0.051, 0.047, 0.021, 0.072, -0.020),
        "MASTER": (0.053, 0.048, 0.022, 0.073, -0.020)}


def main() -> None:
    t = pd.read_csv(f"{sys.argv[1]}/trim_history.csv", index_col=0)
    k = ["day", "day cut", "day cut lo", "day cut hi", "random day cut"]
    rows = [(n, *t.loc[r, k].astype(float)) for r, n in ROWS.items()] + [(n, *v) for n, v in WIDE.items()]
    fig, ax = C.sheet("هل يبقى الربح بعد حذف أفضل 5% وأسوأ 5% من الأيام؟",
                      "صافي الربح في اليوم %، بتكلفة كل دفتر. الترتيب زمني من الأقدم (أعلى) إلى الأحدث. الخط: فترة ثقة 90% بعد الحذف",
                      size=(11, 9.6))
    a = ax[0, 0]
    fig.subplots_adjust(left=0.05, right=0.68, top=0.86, bottom=0.09)
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=C.GRID, lw=0.8)
    a.axvline(0, color=C.SOFT, lw=1.2)
    for i, (name, full, cut, lo, hi, rand) in enumerate(rows):
        c = C.GOOD if lo > 0 else C.BAD if cut < 0 else "#c98500"
        a.plot([lo, hi], [i, i], color=c, lw=3, alpha=0.35, solid_capstyle="round")
        a.plot(rand, i, "|", color=C.SOFT, ms=13, mew=2, label=C.ar("عشوائي بعد الحذف") if not i else None)
        a.plot(full, i, "o", ms=8, mfc="white", mec=C.SOFT, mew=1.5, label=C.ar("قبل الحذف") if not i else None)
        a.plot(cut, i, "o", ms=8, color=c, mec="white", mew=1, label=None)
        a.text(1.02, i, C.ar(f"{name}  {cut:+.3f}"), transform=a.get_yaxis_transform(), va="center", fontsize=10, color=C.INK)
    for c, s in ((C.GOOD, "بعد الحذف: رابح والفترة كلها فوق الصفر"), ("#c98500", "بعد الحذف: رابح لكن غير مؤكد"),
                 (C.BAD, "بعد الحذف: خاسر")):
        a.plot([], [], "o", ms=8, color=c, label=C.ar(s))
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_yticks([])
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.7, -0.04), ncol=5, fontsize=9, columnspacing=1.2)
    fig.savefig(sys.argv[2], dpi=160)


if __name__ == "__main__":
    main()
