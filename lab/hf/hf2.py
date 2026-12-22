"""Round HF2: HF1's A + C on about 60 coins, all history (W) or the trailing 12 months (WR), 4 h and 12 h.
``python lab/hf/hf2.py RAW OUT COINS_FILE`` (COINS_FILE: one comma-separated line, BTCUSDT first)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hf_audit as A  # noqa: E402
import hf_data as D  # noqa: E402
import hf_run as R  # noqa: E402
import hf_sim as X  # noqa: E402


def main() -> None:
    raw, out = sys.argv[1], Path(sys.argv[2])
    D.COINS[:] = Path(sys.argv[3]).read_text().strip().split(",")
    R.TOP = 8
    p = R.Panel.__new__(R.Panel)
    p.load(raw, holdout=False)
    dev = np.asarray(p.q >= R.FIRST_TEST)
    for h in ("4h", "12h"):
        p.set_horizon(h)
        for arm, months in (("W", 0), ("WR", 12)):
            t0 = time.time()
            saved = out / f"score_{arm}_{h}.npy"
            score = np.load(saved) if saved.exists() else R.train_a(p, 0, months=months, workers=4)
            np.save(saved, score)
            d = R.judge(p, R.candidates(p, score, X.JUDGED), 0, months)
            d.drop(columns="q").to_parquet(out / f"judged_{arm}_{h}.parquet")
            t = R.book(d)
            s = R.summary(t, p)
            s["random_day_pct"] = R.random_book(t, p)
            s["ic"] = float(np.nanmean(R.rank_ic(score, p.y)[dev]))
            (out / f"res_{arm}_{h}.json").write_text(json.dumps(s, indent=1))
            print(f"\n== {arm} {h} ({time.time() - t0:.0f} s)\n" + pd.Series(s).to_string())
            cov = {}
            for n in (2, 5, 10, 20):
                R.PER_DAY = float(n)
                z = R.summary(R.book(d), p)
                cov[n] = {k: z[k] for k in ("trades_day", "gross_bp", "net_bp", "delay_gross_bp", "day_mean_pct",
                                            "ci_lo", "ci_hi", "sr_day", "q_pos")}
            R.PER_DAY = 10.0
            print(pd.DataFrame(cov).T.round(3).to_string())
            print(A.audit(p, t).to_string(), flush=True)
            if arm == "W":
                for n, rule in p.rules().items():
                    z = R.summary(R.book(R.as_folds(R.candidates(p, np.where(np.isfinite(score), rule, np.nan),
                                                                 X.JUDGED))), p)
                    print(n, {k: round(z[k], 3) for k in ("net_bp", "day_mean_pct", "sr_day", "q_pos")}, flush=True)
    p.set_horizon("4h")
    ic = R.rank_ic(R.train_a(p, 0, shuffle=True, workers=4), p.y)[dev]
    print("SHUFFLE 4h rank IC", np.nanmean(ic), flush=True)


if __name__ == "__main__":
    main()
