"""Round ARCH, the data once for every arm: ``python lab/arch/arch_prep.py ROOT`` writes ROOT/arch/{meta.npz,Q.npy}.
``Q.npy`` holds MASTER's 158 inputs of one quarter's fold, scaled as in Round DIRECT158 (fitted on its training days),
in half precision (clipped to 3, so the rounding is 0.002). Rows and labels are those of ``wide_direct.Panel``."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    out = root / "arch"
    out.mkdir(exist_ok=True)
    m, uni, names, x, _ = R.prepare(str(root), out)
    px, u = m["px"], uni.to_numpy()
    path = np.stack([(px.shift(-k) / px - 1).to_numpy() for k in range(1, X.HOLD + 1)], axis=2)
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().to_numpy()
    ok = u & np.isfinite(vol) & (np.nan_to_num(vol) > 0)
    ok[:8] = False
    full = ok & np.isfinite(path).all(axis=2)
    for k in ("h", "l"):
        full &= np.isfinite((m[k].shift(-1) / px - 1).to_numpy())
    np.savez(out / "meta.npz", days=uni.index.to_numpy(), coins=uni.columns.to_numpy(str), names=np.array(names),
             ok=ok, full=full, path=path.astype(np.float32), vol=vol.astype(np.float32))
    for q, tr, _, te in R.folds(uni.index):
        end = int(np.flatnonzero(te)[-1]) + 1
        if not (out / f"{q}.npy").exists():
            np.save(out / f"{q}.npy", R.robust_z(x[:end], tr[:end], dtype=np.float16))
        print(q, "training rows", int((full & tr[:, None]).sum()), "days", int((full & tr[:, None]).any(1).sum()),
              flush=True)


if __name__ == "__main__":
    main()
