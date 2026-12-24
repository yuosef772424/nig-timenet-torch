"""The picture of ``panel_long_audit.py`` for the owner (Arabic labels). ``python panel_long_chart.py JSON CSV_FOLDER OUT.png [LATE1H]``"""
import json
import sys

import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_charts as C  # noqa: E402

BLUE = "#257de0"


def bars(a, names, vals, title, unit="%", dec=0):
    col = [C.GOOD if v > 0 else C.BAD for v in vals]
    a.bar(range(len(vals)), vals, color=col, width=0.62)
    a.axhline(0, color=C.SOFT, lw=1)
    pad = (max([*vals, 0]) - min([*vals, 0])) * 0.03
    for i, v in enumerate(vals):
        a.text(i, v + (pad if v >= 0 else -pad), f"{v:+.{dec}f}{unit}", ha="center", va="bottom" if v >= 0 else "top",
               fontsize=9.5, color=C.INK)
    a.set_xticks(range(len(vals)), [C.ar(n) for n in names])
    a.set_title(C.ar(title), fontsize=11.5, color=C.INK, loc="right", pad=12)
    a.margins(y=0.16)
    a.set_yticks([])
    a.grid(visible=False)


def main() -> None:
    j = json.load(open(sys.argv[1]))
    walk = [j["walk 0"], j["walk 1"]]
    d = [pd.read_csv(f"{sys.argv[2]}/walk_{s}.csv", index_col=0, parse_dates=True) for s in (0, 1)]
    m = (d[0] + d[1]) / 2
    fig, ax = C.sheet("نموذج panel (شراء فقط): هل نتائجه موثوقة؟",
                      "حساب حقيقي: خانة ثابتة لكل عملة، بعد التكلفة 0.08% لكل جانب والتمويل، متوسط بذرتين، 2023-01 إلى 2026-06",
                      2, 2, size=(13, 9))
    fig.subplots_adjust(top=0.81, bottom=0.07, left=0.05, right=0.96, hspace=0.42, wspace=0.14)
    a = ax[0, 0]
    for k, c, n in (("model", BLUE, "النموذج"), ("dip", "#f47230", "قاعدة بسيطة: شراء الهابط"), ):
        e = ((1 + m[k]).cumprod() - 1) * 100
        a.plot(e.index, e, color=c, lw=2, label=C.ar(n))
    a.axhline(0, color=C.SOFT, lw=1)
    a.axvspan(pd.Timestamp("2025-06-20"), m.index[-1], color="#f3f3f3", lw=0)
    a.set_title(C.ar("نمو الحساب %، والمظلل آخر سنة"), fontsize=11.5, color=C.INK, loc="right", pad=12)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    mean = lambda f: (f(walk[0]) + f(walk[1])) / 2                   # noqa: E731
    bars(ax[0, 1], [f"{k}{' (نصف)' if k == '2026' else ''}" for k in walk[0]["by year %"]],
         [mean(lambda w, k=k: w["by year %"][k]) for k in walk[0]["by year %"]], "ربح الحساب في كل سنة")
    late = [mean(lambda w, k=k: w["accounts"][k]["a year %"]) for k in ("MODEL with funding", "4 h late", "8 h late", "24 h late")]
    names = ["فورًا", "4 ساعات", "8 ساعات", "24 ساعة"]
    if len(sys.argv) > 4:
        late.insert(1, float(sys.argv[4]))
        names.insert(1, "ساعة")
    bars(ax[1, 0], names, late, "الربح السنوي إذا تأخر الدخول")
    k = [x for x in walk[0]["trades"] if x.startswith("trades at")]
    bars(ax[1, 1], ["1 إلى 5 عملات", "6 إلى 30 عملة", "31 عملة فأكثر"], [mean(lambda w, x=x: w["trades"][x][1]) for x in k],
         "ربح الصفقة حسب عدد العملات المشتراة في الساعة نفسها", dec=2)
    fig.savefig(sys.argv[3], dpi=160)


if __name__ == "__main__":
    main()
