"""Round HF3: HF2's W book with a cap on the open trades a side. ``python lab/hf/hf3.py RAW OUT COINS_FILE H``."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hf_audit as A  # noqa: E402
import hf_data as D  # noqa: E402
import hf_run as R  # noqa: E402

CAPS = {"4h": 2, "12h": 5}


def main() -> None:
    raw, out, h = sys.argv[1], Path(sys.argv[2]), sys.argv[4]
    D.COINS[:] = Path(sys.argv[3]).read_text().strip().split(",")
    p = R.Panel.__new__(R.Panel)
    p.load(raw, holdout=False)
    p.set_horizon(h)
    R.CAP = CAPS[h]
    t = R.book(pd.read_parquet(out / f"judged_W_{h}.parquet"))
    s = R.summary(t, p)
    s["random_day_pct"] = R.random_book(t, p)
    (out / f"res_HF3_{h}.json").write_text(json.dumps(s, indent=1))
    print(f"== HF3 {h}, cap {R.CAP} a side\n" + pd.Series(s).drop("by_q_pct").to_string())
    print(s["by_q_pct"])
    print(A.audit(p, t).to_string())


if __name__ == "__main__":
    main()
