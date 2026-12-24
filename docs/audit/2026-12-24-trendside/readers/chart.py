"""The picture of TRENDSIDE for the owner (Arabic labels). ``python chart.py JSON DAILY.parquet OUT.png``"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_charts as C  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"


def main() -> None:
    r, d = json.load(open(sys.argv[1])), pd.read_parquet(sys.argv[2])
    fig, ax = C.sheet("MASTER: هل نركز على الشراء في الصعود وعلى البيع في الهبوط؟",
                      "من يوليو 2022 إلى يونيو 2026، رسوم 0.16% للصفقة، بعد التمويل", 1, 2, size=(13, 6))
    fig.subplots_adjust(top=0.72, bottom=0.12, left=0.05, right=0.96, wspace=0.14)
    a = ax[0, 1]
    for k, c, n in (("PLAIN", GREY, "MASTER كما هو"), ("LEAN", BLUE, "تركيز 75% مع الاتجاه"), ("ONLY", ORANGE, "جهة واحدة مع الاتجاه الواضح")):
        x = (1 + d[f"MASTER|0.16 %|{k}"]).cumprod() * 100
        a.plot(x.index, x, color=c, lw=2, label=C.ar(n))
    a.axhline(100, color=C.SOFT, lw=1)
    a.set_title(C.ar("نمو 100 دولار"), fontsize=11.5, color=C.INK, loc="right", pad=12)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    b, t = ax[0, 0], r["trades"]["MASTER"]
    names = ("rising (s > 0)", "falling (s < 0)")
    for off, side, c, n in ((-0.19, "long", C.GOOD, "شراء"), (0.19, "short", C.BAD, "بيع")):
        v = [t[f"{k}, {side}"]["mean, fee 0.16"] for k in names]
        b.bar(np.arange(2) + off, v, width=0.36, color=c, label=C.ar(n))
        for i, y in enumerate(v):
            b.text(i + off, y + 0.015, f"{y:+.2f}", ha="center", va="bottom", fontsize=10.5, color=C.INK)
    b.set_xticks(range(2), [C.ar("السوق صاعد"), C.ar("السوق هابط")])
    b.axhline(0, color=C.SOFT, lw=1)
    b.set_yticks([])
    b.grid(visible=False)
    b.margins(y=0.25)
    b.set_title(C.ar("متوسط ربح الصفقة % (تُغلق بعد 5 أيام)"), fontsize=11.5, color=C.INK, loc="right", pad=12)
    b.legend(frameon=False, loc="upper right", fontsize=10, ncols=2)
    fig.savefig(sys.argv[3], dpi=160)


if __name__ == "__main__":
    main()
