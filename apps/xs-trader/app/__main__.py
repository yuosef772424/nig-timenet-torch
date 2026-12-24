"""``./xs`` (start), ``./xs keys testnet|live``, ``./xs mode paper|testnet|live``, ``./xs check``."""
import getpass
import shutil
import subprocess
import sys
import threading

import numpy as np

from . import desk as D
from . import engine as E
from . import older as O
from .exchange import LIVE, TESTNET, Api, Refused, Unknown
from .server import secret, serve

PORT = 8777
WARNING = """
تداول بأموال حقيقية. اقرأ قبل أن تكتب LIVE:
- الربح لم يثبت بعد على أيام جديدة. على العملات المختومة كان ربح النموذج الأصلي نحو 4% سنويًا، ومداه يشمل الصفر.
- الهامش صغير (نحو 0.5% للصفقة)، وقد يأكله الانزلاق السعري.
- لا يوجد وقف خسارة. صفقة بيع واحدة قد تخسر أكثر من مبلغها إذا قفزت العملة.
- ابدأ بشبكة testnet، ثم بمبلغ تتحمل خسارته كله.
"""


def check() -> None:
    """The models on this phone against the answers of the original code (PANEL and IR: of this code where it was compared with it)."""
    if not (E.MODEL / "weights.npz").exists():
        raise SystemExit("ملف نموذج MASTER غير موجود (model/weights.npz). فك الملف المضغوط فوق المجلد القديم، ولا تحذفه.")
    z, net = np.load(E.MODEL / "check.npz"), E.load_model()
    gap = max(float(np.abs(E.master(z["x"], w) - y).max()) for w, y in zip(net["nets"], z["y"], strict=True))
    risk = float(np.abs(E.jump_risk(z["risk_x"], net["trees"]) - z["risk_y"]).max())
    old = max(float(np.abs(O.forecast(z["old_x"], w) - y).max()) for w, y in zip(O.load()[0].values(), z["old_y"], strict=True))
    print(f"أكبر فرق: MASTER {gap:.1e}، الخطر {risk:.1e}، PANEL وIR {old:.1e}")
    if gap > 1e-3 or risk > 1e-6 or old > 1e-5:
        raise SystemExit("أحد النماذج لا يعطي النتيجة الصحيحة على هذا الجهاز. لا تستخدم البرنامج.")
    print("النماذج سليمة")


def keys(mode: str) -> None:
    print("المفاتيح تُحفظ على هذا الجهاز فقط. عطّل صلاحية السحب (Withdrawals) في Binance، وفعّل Futures فقط.")
    key, sec = input("API Key: ").strip(), getpass.getpass("Secret (لن يظهر أثناء الكتابة): ").strip()
    api = Api(LIVE if mode == "live" else TESTNET, key, sec)
    try:
        a = api.call("GET", "/fapi/v3/account", signed=True)
    except (Refused, Unknown) as e:
        raise SystemExit(f"لم تُحفظ. الجواب: {e}") from None
    D.write(D.HOME / f"keys-{mode}.json", {"key": key, "secret": sec}, private=True)
    print(f"حُفظت. الرصيد {float(a['totalMarginBalance']):.2f} USDT.  التالي:  ./xs mode {mode}")


def main() -> None:
    a = sys.argv[1:]
    D.HOME.mkdir(parents=True, exist_ok=True)
    if a[:1] == ["check"]:
        return check()
    if a[:1] == ["keys"] and a[1:] in (["testnet"], ["live"]):
        return keys(a[1])
    if a[:1] == ["mode"] and len(a) == 2 and a[1] in D.MODES:
        if a[1] == "live":
            print(WARNING)
            if input("اكتب LIVE للمتابعة: ").strip() != "LIVE":
                raise SystemExit("لم يتغير شيء")
        D.write(D.HOME / "config.json", D.config() | {"mode": a[1]})
        return print(f"الوضع الآن: {a[1]}. شغّل ./xs من جديد")
    if a:
        raise SystemExit(__doc__)
    desk, key = D.Desk(), secret()
    try:
        server = serve(desk, PORT, key)
    except OSError:
        raise SystemExit(f"المنفذ {PORT} مستخدم: البرنامج يعمل في نافذة أخرى") from None
    link = f"http://127.0.0.1:{PORT}/?k={key}"
    for work in (desk.loop, desk.quick):
        threading.Thread(target=work, daemon=True).start()
    print(f"\nالوضع: {desk.mode}\nافتح هذا الرابط في المتصفح:\n\n{link}\n\nللإيقاف: Ctrl+C", flush=True)
    if shutil.which("termux-open-url"):
        subprocess.run(["termux-open-url", link], check=False)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nتوقف. الصفقات المفتوحة لن تُغلق بعد 5 أيام حتى تشغّل البرنامج مرة أخرى.")


if __name__ == "__main__":
    main()
