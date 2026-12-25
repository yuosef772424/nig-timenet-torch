"""XS1 on the CPU: the references (ridge and four rules) and the LGB arm. ``python lab/xs/xs_run.py ROOT OUT``."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402

JUDGED, EARLY = ("2024-07-01", "2026-06-30"), ("2022-07-01", "2024-06-30")
#: Qlib's published LightGBM parameters for Alpha158 (examples/benchmarks/LightGBM)
QLIB_LGB = {"objective": "mse", "colsample_bytree": 0.8879, "learning_rate": 0.2, "subsample": 0.8789,
            "lambda_l1": 205.6999, "lambda_l2": 580.9768, "max_depth": 8, "num_leaves": 210, "verbosity": -1}
GAP = pd.Timedelta(days=X.HOLD + 2)


def prepare(root: str, out: Path, holdout: bool = False):
    m = X.load(root, holdout)
    uni = X.universe(m)
    f = X.alpha158(m)
    x = np.stack([v.to_numpy(np.float32) for v in f.values()], axis=2)
    x[~np.isfinite(x)] = np.nan
    return m, uni, list(f), x, X.label(m, uni)


def cs_z(y: pd.DataFrame, drop: float = 0.0) -> np.ndarray:
    """Qlib's CSZScoreNorm; ``drop``: MASTER's DropExtremeLabel share, half in each tail."""
    if drop:
        r = y.rank(axis=1, pct=True)
        y = y.where((r > drop / 2) & (r <= 1 - drop / 2))
    return y.sub(y.mean(axis=1), axis=0).div(y.std(axis=1), axis=0).to_numpy()


def folds(index: pd.DatetimeIndex, start: str = "2022-07-01"):
    """(train, validation, test) day masks per quarter; no label crosses into the next part."""
    for q in pd.period_range(start, index[-1], freq="Q"):
        v0 = q.start_time - pd.Timedelta(days=180)
        yield (q, index < v0 - GAP, (index >= v0) & (index < q.start_time - GAP),
               (index >= q.start_time) & (index <= q.end_time))


def robust_fit(x: np.ndarray, rows: np.ndarray, coins: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The median and the scaled MAD of each feature on the training rows (every seventh day)."""
    s = x[np.flatnonzero(rows)[::7]]                               # x may lie on the disk: only these rows are read
    s = s if coins is None else s[:, coins]
    s = s.reshape(-1, x.shape[2])
    s = s[np.isfinite(s).any(axis=1)]
    med = np.nanmedian(s, axis=0)
    return med, np.nanmedian(np.abs(s - med), axis=0) * 1.4826 + 1e-12


def robust_z(x: np.ndarray, rows: np.ndarray, coins: np.ndarray | None = None, dtype=np.float32) -> np.ndarray:
    """Qlib's RobustZScoreNorm (clip 3, fitted on the training rows, of ``coins`` only if given) + Fillna(0)."""
    med, mad = robust_fit(x, rows, coins)
    out = np.empty(x.shape, dtype)
    for j in range(x.shape[2]):                                    # one feature at a time: the whole array is 1.5 GB
        out[..., j] = np.nan_to_num(np.clip((x[..., j] - med[j]) / mad[j], -3, 3))
    return out


def lgb_signal(x, z, uni, index, seed: int, threads: int = 2) -> np.ndarray:
    import lightgbm as lgb
    out, u = np.full(z.shape, np.nan), uni.to_numpy()
    for _, tr, va, te in folds(index):
        a, b = (np.isfinite(z) & u & k[:, None] for k in (tr, va))
        ds = lgb.Dataset(x[a], z[a])
        mod = lgb.train({**QLIB_LGB, "seed": seed, "num_threads": threads}, ds, 1000,
                        valid_sets=[lgb.Dataset(x[b], z[b], reference=ds)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        k = u & te[:, None]
        out[k] = mod.predict(x[k], num_threads=threads)
    return out


def ridge_signal(x, z, uni, index, lam: float = 1e3) -> np.ndarray:
    out, u = np.full(z.shape, np.nan), uni.to_numpy()
    for _, tr, va, te in folds(index):
        keep = tr | va
        n = robust_z(x[keep | te], keep[keep | te])
        a = (np.isfinite(z) & u)[keep | te] & keep[keep | te][:, None]
        xx, yy = n[a].astype(np.float64), z[keep | te][a]
        coef = np.linalg.solve(xx.T @ xx + lam * np.eye(xx.shape[1]), xx.T @ yy)
        k = u[keep | te] & te[keep | te][:, None]
        full = np.full((n.shape[0], n.shape[1]), np.nan)
        full[k] = n[k] @ coef
        out[te] = full[te[keep | te]]
    return out


def rules(m: dict) -> dict[str, pd.DataFrame]:
    lc = np.log(m["c"])
    return {"REV5": -(lc - lc.shift(5)), "MOM30": lc - lc.shift(30),
            "LOWVOL": -lc.diff().rolling(60, min_periods=40).std(),
            "CARRY": -m["fund"].shift(2).rolling(7).mean()}   # row d - 1 runs past the decision (to d 04:00)


def main() -> None:
    root, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    m, uni, names, x, y = prepare(root, out)
    print("features", len(names), "days", len(y), "coins", y.shape[1], "coins a day (judged)",
          round(float(uni.loc[JUDGED[0]:].sum(axis=1).mean())), flush=True)
    z = cs_z(y)

    def frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, y.index, y.columns)

    sig = {**rules(m), "RIDGE": frame(ridge_signal(x, z, uni, y.index))}
    for seed in (0, 1):
        sig[f"LGB_s{seed}"] = frame(lgb_signal(x, z, uni, y.index, seed))
    pd.to_pickle(sig, out / "signals.pkl")
    for name, span in (("JUDGED", JUDGED), ("EARLY (printed only)", EARLY)):
        t = pd.DataFrame({k: B.read(s, m, uni, y, *span) for k, s in sig.items()}).T
        print(f"\n{name} {span}\n" + t.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)


if __name__ == "__main__":
    main()
