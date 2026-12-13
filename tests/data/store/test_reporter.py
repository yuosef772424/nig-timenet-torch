"""BuildReporter lines, summary and log; rss_mb / malloc_trim helpers."""

import json

import pytest

from nig_timenet_torch.data.store.reporter import BuildReporter, fmt_ms, malloc_trim, rss_mb


def test_lines_and_summary(tmp_path):
    lines = []
    r = BuildReporter(4, out=lines.append)
    r.coin("BTCUSDT", "ok", 1234, 1.25, 1_577_836_800_000, 1_609_459_200_000)
    r.coin("XUSDT", "missing")
    r.coin("YUSDT", "error", message="ValueError: bad")
    r.coin("ZUSDT", "empty")
    assert lines[0].startswith("[1/4] ok BTCUSDT: 1,234 rows (2020-01-01 00:00 .. 2021-01-01 00:00 UTC) 1.2 s, RSS ")
    assert lines[1] == "[2/4] -- XUSDT: missing" and lines[2] == "[3/4] !! YUSDT: error ValueError: bad"
    assert lines[3] == "[4/4] -- ZUSDT: empty"
    r.summary(5_000_000)
    assert lines[4].startswith("done 1, empty 1, missing 1, failed 1; 1,234 rows, peak RSS ")
    assert lines[4].endswith("5.0 MB on disk") and lines[5] == 'failed: ["YUSDT"]'
    r.write(tmp_path / "log.json")
    log = json.loads((tmp_path / "log.json").read_text())
    assert log["BTCUSDT"]["status"] == "ok" and log["BTCUSDT"]["rows"] == 1234
    assert log["YUSDT"]["message"] == "ValueError: bad"
    assert set(log["BTCUSDT"]) == {"status", "rows", "seconds", "rss_mb", "message"}


def test_unknown_status_and_helpers():
    with pytest.raises(ValueError, match="status"):
        BuildReporter(1, out=lambda s: None).coin("A", "weird")
    assert rss_mb() > 0 and fmt_ms(None) == "-"
    malloc_trim()
