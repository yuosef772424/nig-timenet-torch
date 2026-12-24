"""The picture of PANELMIX for the owner (Arabic labels). ``python panel_mix_chart.py DAYS.csv OUT.png``"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_charts as C  # noqa: E402

GREY, BLUE = "#9a9a9a", "#257de0"


def main() -> None:
    d = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True)
    m, x = d["MASTER"], 0.8 * d["MASTER"] + 0.2 * d["PANEL"]
    fig, ax = C.sheet("هل يفيد مزج 20% من توقيت panel مع MASTER؟",
                      "بعد التكلفة والتمويل، 2023-01 إلى 2026-06. النسبة 80/20 ثُبّتت قبل رؤية النتيجة", 1, 2, size=(13, 5.6))
    fig.subplots_adjust(top=0.72, bottom=0.1, left=0.05, right=0.96, wspace=0.14)
    a = ax.flat[0]
    for s, c, n in ((m, GREY, "MASTER وحده"), (x, BLUE, "80% MASTER + 20% panel")):
        a.plot(d.index, ((1 + s).cumprod() - 1) * 100, color=c, lw=2, label=C.ar(n))
    a.axhline(0, color=C.SOFT, lw=1)
    a.set_title(C.ar("نمو الحساب %"), fontsize=11.5, color=C.INK, loc="right", pad=12)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    b, first = ax.flat[1], d.index < "2024-07-01"
    parts = [(first, "2023 إلى 6-2024"), (~first, "7-2024 إلى 6-2026"), (d.index >= "2025-06-15", "آخر سنة وحدها")]
    for off, s, c, n in ((-0.19, m, GREY, "MASTER وحده"), (0.19, x, BLUE, "المزيج")):
        v = [s[k].mean() / s[k].std(ddof=0) * 365 ** 0.5 for k, _ in parts]
        b.bar(np.arange(3) + off, v, width=0.36, color=c, label=C.ar(n))
        for i, y in enumerate(v):
            b.text(i + off, y + 0.03, f"{y:.2f}", ha="center", va="bottom", fontsize=9.5, color=C.INK)
    b.set_xticks(range(3), [C.ar(n) for _, n in parts])
    b.set_yticks([])
    b.grid(visible=False)
    b.margins(y=0.25)
    b.set_title(C.ar("شارب (الربح مقابل التذبذب)، الأعلى أفضل"), fontsize=11.5, color=C.INK, loc="right", pad=12)
    b.legend(frameon=False, loc="upper left", fontsize=10, ncols=2)
    fig.savefig(sys.argv[2], dpi=160)


if __name__ == "__main__":
    main()
