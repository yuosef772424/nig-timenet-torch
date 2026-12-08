"""doctor/bench.py: one rolling fold timed phase by phase, then the train step alone (CPU, fixture artifact)."""
import json

import pytest

from nig_timenet_torch.doctor import bench
from tests.data_io.helpers import art  # noqa: F401  (fixture)

pytestmark = pytest.mark.slow


def test_bench_times_every_phase(tmp_path, art, capsys):  # noqa: F811
    config = {"device": "cpu", "run_dir": str(tmp_path / "run"), "artifact": str(art), "batch_size": 64, "lr": 1e-3,
              "max_rows": 200, "split": {"cross_section": True},
              "rolling": {"train_span": "20D", "test_span": "7D", "step": "10D", "embargo": "1D", "max_folds": 2}}
    cp = tmp_path / "c.json"
    cp.write_text(json.dumps(config))
    assert bench.main(["--config", str(cp), "--out", str(tmp_path / "b"), "--epochs", "1", "--steps", "3"]) == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("BENCH ")][-1]
    res = json.loads(line[6:])
    assert set(res["phases_s"]) == {"load_data", "prepare_split", "build", "fit", "test_step", "battery_step",
                                    "write_table"}
    assert len(res["epoch_s"]) == 1 and res["step_ms_data_on_device"] > 0
