"""build_store -> open_store round trip, resume, failures, sealed coins, workers, disk check."""

import json

import numpy as np
import pytest

from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.reporter import BuildReporter
from nig_timenet_torch.data.store.settings import StoreSettings
from nig_timenet_torch.data_io.lock import load_lock
from tests.data.store.conftest import BASE_MS, make_bars

COINS = ("P1USDT", "P2USDT", "P3USDT", "P4USDT", "P5USDT")
QC = ({"name": "t_flat"},)


def settings(tmp_path, **kw) -> StoreSettings:
    d = {"source": {"name": "t_mem"}, "coins": COINS, "out": str(tmp_path / "store"), "qc": QC, "workers": 2}
    d.update(kw)
    return StoreSettings.from_dict(d)


def quiet(total=0):
    lines = []
    return BuildReporter(total, out=lines.append), lines


def test_round_trip_five_coins(tmp_path, probe):
    s = settings(tmp_path)
    rep, lines = quiet(5)
    m = build_store(s, rep)
    st = open_store(s.out)
    assert st.coins == COINS and st.base_frame == "15m" and m["coins"] == 5 and m["rows"] == 5 * 60
    assert st.columns[0] == "ts" and set(m["qc"]) == {"t_flat"} and m["sealed_dropped"] == []
    for name in COINS:
        truth = make_bars(name, 60)
        bars = st.bars(name)
        assert bars["ts"].dtype == np.int64 and bars["close"].dtype == np.float64
        for c, v in truth.items():
            np.testing.assert_array_equal(bars[c], v)       # sorted, de-duplicated, LAST duplicate kept
        assert np.isnan(bars["trades"]).all()               # an optional column the coin lacks is NaN
        assert st.qc(name, "t_flat").dtype == bool and len(st.qc(name, "t_flat")) == 60
        assert st.info(name)["last_real_ts"] == int(truth["ts"][-1])
    assert st.bars("P2USDT", ["close", "ts"])["close"].shape == (60,)
    rpt = json.loads((tmp_path / "store" / "qc_report.json").read_text())
    assert rpt["P1USDT"]["duplicates_dropped"] == 1 and rpt["P1USDT"]["gaps"] == 0 and "t_flat" in rpt["P1USDT"]["qc"]
    log = json.loads((tmp_path / "store" / "build_log.json").read_text())
    assert {r["status"] for r in log.values()} == {"ok"}
    assert any("store size estimate" in ln for ln in lines) and len(list((tmp_path / "store" / "parts").iterdir())) == 5
    with pytest.raises(KeyError, match="unknown coin"):
        st.bars("ZZZ")
    with pytest.raises(KeyError, match="unknown qc check"):
        st.qc("P1USDT", "nope")


def test_resume_reads_no_coin_and_a_changed_file_only_its_coin(tmp_path, probe):
    root = tmp_path / "src"
    root.mkdir()
    for n in COINS:
        (root / f"{n}.txt").write_text("v1")
    s = settings(tmp_path, source={"name": "t_mem", "params": {"root": str(root)}})
    build_store(s, quiet(5)[0])
    assert sorted(probe.calls) == sorted(COINS)
    probe.calls.clear()
    build_store(s, quiet(5)[0])
    assert probe.calls == []
    (root / "P3USDT.txt").write_text("version two")
    before = open_store(s.out).bars("P2USDT")["close"].copy()
    build_store(s, quiet(5)[0])
    assert probe.calls == ["P3USDT"]
    st = open_store(s.out)
    np.testing.assert_array_equal(st.bars("P3USDT")["close"], make_bars("P3USDT", 60, "version two")["close"])
    np.testing.assert_array_equal(st.bars("P2USDT")["close"], before)


def test_failing_missing_and_empty_coins_do_not_stop_the_rest(tmp_path, probe):
    probe.fail = {"P2USDT"}
    root = tmp_path / "src"
    root.mkdir()
    for n in ("P1USDT", "P2USDT", "EMPTYUSDT", "P4USDT"):
        (root / f"{n}.txt").write_text("x")      # P3USDT has no file -> missing
    s = settings(tmp_path, coins=("P1USDT", "P2USDT", "P3USDT", "P4USDT", "EMPTYUSDT"),
                 source={"name": "t_mem", "params": {"root": str(root)}})
    rep, lines = quiet(5)
    m = build_store(s, rep)
    assert open_store(s.out).coins == ("P1USDT", "P4USDT") and m["coins"] == 2
    log = json.loads((tmp_path / "store" / "build_log.json").read_text())
    assert {n: r["status"] for n, r in log.items()} == {"P1USDT": "ok", "P2USDT": "error", "P3USDT": "missing",
                                                         "P4USDT": "ok", "EMPTYUSDT": "empty"}
    assert "boom" in log["P2USDT"]["message"]
    assert any("!! P2USDT: error" in ln for ln in lines) and "failed 1" in lines[-2]
    probe.fail = set()                    # a re-run retries the failed coin only (missing / empty are retried too)
    probe.calls.clear()
    build_store(s, quiet(5)[0])
    assert "P1USDT" not in probe.calls and "P2USDT" in probe.calls


def test_sealed_coins_are_dropped_and_named_in_the_manifest(tmp_path, probe):
    sealed = load_lock().sealed[0]
    s = settings(tmp_path, coins=("P1USDT", sealed))
    rep, lines = quiet(1)
    m = build_store(s, rep)
    assert m["sealed_dropped"] == [sealed] and open_store(s.out).coins == ("P1USDT",)
    assert sealed not in probe.calls and m["time_seal"].startswith("20") and "1 sealed coins dropped" in lines[0]


def test_at_most_workers_coins_in_flight(tmp_path, probe):
    probe.delay = 0.03
    build_store(settings(tmp_path, workers=2, coins=tuple(f"K{i}USDT" for i in range(8))), quiet(8)[0])
    assert probe.peak == 2


def test_ram_cap_serialises_coins(tmp_path, probe, monkeypatch):
    monkeypatch.setattr("nig_timenet_torch.data.store.build.rss_mb", lambda: 10_000.0)
    probe.delay = 0.02
    build_store(settings(tmp_path, workers=4, ram_cap_mb=1), quiet(5)[0])
    assert probe.peak == 1


def test_not_enough_disk_raises_a_clear_error(tmp_path, probe, monkeypatch):
    class Usage:
        free = 10
    monkeypatch.setattr("nig_timenet_torch.data.store.build.shutil.disk_usage", lambda p: Usage)
    with pytest.raises(OSError, match="not enough free disk"):
        build_store(settings(tmp_path), quiet(5)[0])
    assert not (tmp_path / "store" / "manifest.json").exists()


def test_keep_parts_false_deletes_them_and_default_qc_is_every_check(tmp_path, probe):
    from nig_timenet_torch.data.store.qc import QC_CHECKS
    s = settings(tmp_path, keep_parts=False, qc=())
    m = build_store(s, quiet(5)[0])
    assert not (tmp_path / "store" / "parts").exists() and set(m["qc"]) == set(QC_CHECKS.names())
    assert open_store(s.out).qc("P1USDT", "t_flat").shape == (60,)


def test_settings_are_strict(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        StoreSettings.from_dict({"wrokers": 2})
    with pytest.raises(ValueError, match="not both"):
        StoreSettings(coins=("A",), coins_file="x")
    with pytest.raises(ValueError, match="base_frame"):
        StoreSettings(base_frame="15x")
    s = StoreSettings(out="o", coins=["A", "B"], qc=[{"name": "t_flat"}])
    assert StoreSettings.from_dict(json.loads(json.dumps(s.to_dict()))) == s and s.base_ms == BASE_MS
    with pytest.raises(ValueError, match="no coins"):
        build_store(StoreSettings(out=str(tmp_path / "x"), source={"name": "t_mem"}))
