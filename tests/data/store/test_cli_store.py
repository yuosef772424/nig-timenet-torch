"""`nig-data store` end to end on the test source: config file, --set, --coins-file, resume."""

import json

from nig_timenet_torch.data.cli import main
from nig_timenet_torch.data.store.reader import open_store


def test_store_command_end_to_end(tmp_path, probe, capsys):
    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps({"source": {"name": "t_mem", "params": {"n": 30}}, "out": str(tmp_path / "s"),
                               "qc": [{"name": "t_flat"}], "workers": 2}))
    coins = tmp_path / "coins.txt"
    coins.write_text("# test coins\nP1USDT\nP2USDT  # second\n\n")
    assert main(["store", "--config", str(cfg), "--coins-file", str(coins), "--set", "workers=1"]) == 0
    out = capsys.readouterr().out
    assert "[2/2] ok P2USDT: 30 rows" in out and "store written to" in out and "(60 rows, 2 coins)" in out
    st = open_store(tmp_path / "s")
    assert st.coins == ("P1USDT", "P2USDT") and st.bars("P1USDT")["ts"].shape == (30,)
    probe.calls.clear()
    assert main(["store", "--config", str(cfg), "--coins-file", str(coins)]) == 0
    assert probe.calls == []
