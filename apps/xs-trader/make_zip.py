"""Builds xs-trader.zip for the phone: this folder and the frozen models of the project. ``python make_zip.py [OUT]``."""
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP, MODEL = HERE.parents[1], HERE / "model"


def fill() -> None:
    """The large files are not kept twice in the repository: they are copied from where they are frozen."""
    xs = TOP / "lab" / "xs"
    for src, name in ((xs / "frozen_masterens/weights.npz", "weights.npz"), (xs / "frozen_masterens/LICENSE", "LICENSE-MASTER"),
                      (xs / "frozen_shortrisk/up_shock.txt", "up_shock.txt")):
        (MODEL / name).write_bytes(src.read_bytes())
    sealed = json.loads((TOP / "src/nig_timenet_torch/data/resources/holdout.json").read_text())["sealed"]
    (MODEL / "sealed.json").write_text(json.dumps(sealed))


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "xs-trader.zip")
    fill()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(HERE.rglob("*")):
            r = f.relative_to(HERE)
            if f.is_file() and f != out and "__pycache__" not in r.parts and not any(p.startswith(".") for p in r.parts):
                i = zipfile.ZipInfo.from_file(f, f"xs-trader/{r}")
                i.compress_type = zipfile.ZIP_DEFLATED
                i.external_attr = (0o755 if r.name in ("xs", "install.sh") else 0o644) << 16
                z.writestr(i, f.read_bytes())
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
