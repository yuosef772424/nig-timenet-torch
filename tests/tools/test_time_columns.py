"""tools.time_columns prints one line per registered past column."""

from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.reporter import BuildReporter
from nig_timenet_torch.data.store.settings import StoreSettings
from tools.time_columns import time_columns


def test_time_columns_lists_every_past_column(tmp_path):
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 3}}, coins=("P1USDT", "P2USDT"),
                      out=str(tmp_path / "s"), workers=1)
    build_store(s, BuildReporter(2, out=lambda line: None))
    lines = []
    res = time_columns(tmp_path / "s", "15m", 200, only={"log_moves", "jump", "orth_natr"}, out=lines.append)
    assert [r[0] for r in res] == ["log_moves", "jump", "orth_natr"] and len(lines) == 3 and res[0][2] == 200
