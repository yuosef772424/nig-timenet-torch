"""The run steps (workflow/run.py) on the fixture artifact: settings are strict, steps run in order and write the
outputs the jobs and notebooks rely on."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.trainer import checkpoint
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow import run_common
from nig_timenet_torch.workflow.settings import RunSettings

# rule E3: 11 s locally; the fast suite was over budget (runs in CI's slow step)
pytestmark = pytest.mark.slow


def settings(art_dir, tmp_path, **over):  # noqa: F811
    base = RunSettings(run_dir=str(tmp_path / "run"), data=LoaderSettings(name=str(art_dir)))
    return updated(base, {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", **over})


def test_settings_are_strict(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        from_dict(RunSettings, {"run_dir": "x", "epochs": 3})
    with pytest.raises(ValueError, match="run_dir"):
        RunSettings(run_dir="")
    with pytest.raises(ValueError, match="together"):
        updated(RunSettings(run_dir="x"), {"split.train_end": "2026-01-01"})
    with pytest.raises(ValueError, match="max_rows"):
        updated(RunSettings(run_dir="x"), {"split.max_rows": 0})


def test_steps_need_their_predecessors(art, tmp_path):  # noqa: F811
    r = steps.prepare(settings(art, tmp_path), tmp_path / "out")
    with pytest.raises(RuntimeError, match="build"):
        steps.train(r)
    steps.build(r)
    with pytest.raises(RuntimeError, match="train"):
        steps.test_step(r)


def test_run_all_writes_the_reports_and_smoke_mode_limits_rows(art, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    r = steps.run_all(settings(art, tmp_path, **{"split.max_rows": 60, "evaluation.health_max_rows": 40}), out)
    assert all(len(r.idx[k]) <= 60 for k in ("train", "val", "test"))
    for name in ("test_report.json", "health_report.json", "health_report.md", "battery_report.txt",
                 "battery_profit.json"):
        assert (out / name).is_file()
    summary = steps.write_summary(r)
    assert summary["max_rows"] == 60 and summary["epochs_done"] == 1 and (out / steps.SUMMARY).is_file()
    # owner 2026-11-22: the saved battery table carries the ATR of each row (the take-profit-at-ATR section reads it);
    # the fixture's windows have no high / low channels, so it is the last bar's NATR_14 (stored / PERCENT_SCALE)
    import pandas as pd

    from nig_timenet_torch.data.scaling import PERCENT_SCALE
    from nig_timenet_torch.workflow.battery_run import NATR_FEATURE, table_path
    table = pd.read_parquet(table_path(out, "test"))
    ds = r.dataset
    fo = list(ds["feature_order"])
    natr = np.asarray(ds[run_common.input_key(ds)])[r.idx["test"], -1, fo.index(NATR_FEATURE)] * PERCENT_SCALE / 100
    assert np.allclose(table["atr"].to_numpy(), np.log1p(natr)) and (table["atr"] > 0).all()
    assert "TAKE-PROFIT AT k x ATR" in (out / "battery_report.txt").read_text()
    assert json.loads((out / "test_report.json").read_text())["n_rows"] == len(r.idx["test"])


def test_battery_can_be_switched_off(art, tmp_path):  # noqa: F811
    out = tmp_path / "out"
    r = steps.run_all(settings(art, tmp_path, **{"evaluation.battery.enabled": False}), out)
    assert not (out / "battery_report.txt").exists() and steps.battery_step(r) == {}


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_battery_reruns_from_the_finished_folder_alone(art, tmp_path):  # noqa: F811
    from nig_timenet_torch.workflow.battery_run import battery_from_folder, render
    out = tmp_path / "out"
    r = steps.run_all(settings(art, tmp_path), out)
    again = battery_from_folder(out, cost=0.0008)
    assert render(again) == (out / "battery_report.txt").read_text()
    other = battery_from_folder(out, cost=0.002, n_variants=3, out_dir=tmp_path / "again")
    assert "0.2000%" in other["trades"]["note"] and (tmp_path / "again" / "battery_profit.json").is_file()
    assert r.settings.evaluation.battery.cost_per_side == 0.0008
    with pytest.raises(FileNotFoundError, match="battery tables"):
        battery_from_folder(tmp_path)


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_restore_rereads_a_finished_run_folder_without_training(art, tmp_path):  # noqa: F811
    """T5r: restore() puts the best weights of a finished run folder in a freshly built model; its test report equals
    the trained run's; a changed seed (another identity) is refused."""
    s = settings(art, tmp_path)
    trained = steps.run_all(s, tmp_path / "out1")
    rep1 = json.loads((tmp_path / "out1" / "test_report.json").read_text())
    r = steps.restore(steps.build(steps.prepare(s, tmp_path / "out2")))
    assert r.result.best_epoch == trained.result.best_epoch and r.result.restored_best
    rep2 = json.loads(json.dumps(steps.test_step(r), default=float))
    assert rep2 == rep1  # the same weights on the same rows (CPU, deterministic)
    other = steps.build(steps.prepare(updated(s, {"train.seed": 7})))
    with pytest.raises(ValueError, match="identity changed"):
        steps.restore(other)
    empty = steps.build(steps.prepare(updated(s, {"run_dir": str(tmp_path / "none")})))
    with pytest.raises(FileNotFoundError, match="nothing to restore"):
        steps.restore(empty)


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_restore_last_loads_the_last_epoch_weights_not_the_best(art, tmp_path):  # noqa: F811
    """weights="last" puts the weights after the LAST finished epoch (checkpoint.pt) in the model, weights="best"
    (the default) best.pt; an unknown name raises."""
    s = settings(art, tmp_path)
    steps.run_all(s, tmp_path / "out1")
    ckpt = checkpoint.load_checkpoint(Path(s.run_dir))

    def weights_after(**kw):
        r = steps.restore(steps.build(steps.prepare(s, tmp_path / "out2")), **kw)
        return r, r.trainer.model.state_dict()

    r_last, w_last = weights_after(weights="last")
    assert not r_last.result.restored_best
    assert all(torch.equal(w_last[k], v) for k, v in ckpt["model"].items())
    best = checkpoint.load_best(Path(s.run_dir))
    _, w_default = weights_after()
    assert all(torch.equal(w_default[k], v) for k, v in best.items())
    with pytest.raises(ValueError, match="weights must be one of"):
        steps.restore(steps.build(steps.prepare(s, tmp_path / "out3")), weights="newest")


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_fit_without_restore_best_weights_leaves_the_last_epoch_in_the_model(art, tmp_path):  # noqa: F811
    """train.early_stop.restore_best_weights=False: after fit the model holds the weights of the last finished epoch
    (the ones checkpoint.pt keeps), so every report step reads them."""
    s = updated(settings(art, tmp_path), {"train.early_stop.restore_best_weights": False})
    r = steps.run_all(s, tmp_path / "out")
    ckpt = checkpoint.load_checkpoint(Path(s.run_dir))
    w = r.trainer.model.state_dict()
    assert not r.result.restored_best
    assert all(torch.equal(w[k], v) for k, v in ckpt["model"].items())


def test_exclude_coins_removes_their_rows_from_every_split_and_keeps_the_cut_dates(art, tmp_path):  # noqa: F811
    from nig_timenet_torch.workflow.flat_run import row_coins
    base = steps.prepare(settings(art, tmp_path))
    names = [b["name"] for b in base.dataset["asset_bounds"]]
    gone = [names[0], names[1].replace("USDT", "").lower()]  # one exact, one without USDT and in lower case
    r = steps.prepare(settings(art, tmp_path, **{"split.exclude_coins": gone}))
    keep = {n for n in names[:2]}
    for stage in ("train", "val", "test"):
        assert not keep & set(row_coins(r.dataset, r.idx[stage]).astype(str))
        want = base.idx[stage][~np.isin(row_coins(base.dataset, base.idx[stage]).astype(str), list(keep))]
        assert np.array_equal(r.idx[stage], want)  # nothing else moved
    assert r.bounds == base.bounds
    assert len(r.x["train"]) < len(base.x["train"])


def test_exclude_coins_refuses_unknown_names_and_removing_everything(art, tmp_path):  # noqa: F811
    with pytest.raises(ValueError, match="not coins of this artifact"):
        steps.prepare(settings(art, tmp_path, **{"split.exclude_coins": ["NOPEUSDT"]}))
    names = [b["name"] for b in steps.prepare(settings(art, tmp_path)).dataset["asset_bounds"]]
    with pytest.raises(ValueError, match="every coin"):
        steps.prepare(settings(art, tmp_path, **{"split.exclude_coins": names}))
    with pytest.raises(ValueError, match="coin names"):
        updated(RunSettings(run_dir="x"), {"split.exclude_coins": [""]})


def test_train_stride_keeps_every_kth_train_timestamp_and_every_val_test_row(art, tmp_path):  # noqa: F811
    """owner 2026-12-08: train on every 16th timestamp (all coins of it together), judge on every row."""
    from nig_timenet_torch.core.schema import TS_COL
    base = steps.prepare(settings(art, tmp_path))
    r = steps.prepare(settings(art, tmp_path, **{"split.train_stride": 3}))
    ts = np.asarray(base.dataset["last_candles"])[:, TS_COL].astype(np.int64)
    uniq = np.unique(ts[base.idx["train"]])
    assert np.array_equal(r.idx["train"], base.idx["train"][np.isin(ts[base.idx["train"]], uniq[::3])])
    assert set(np.unique(ts[r.idx["train"]])) == set(uniq[::3])          # whole timestamps, every coin of each
    for stage in ("val", "test"):
        assert np.array_equal(r.idx[stage], base.idx[stage])
    assert r.bounds == base.bounds
    assert np.array_equal(run_common.time_stride_rows(base.dataset, base.idx["train"], 1), base.idx["train"])
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="train_stride"):
            updated(RunSettings(run_dir="x"), {"split.train_stride": bad})


def test_cross_section_run_holds_whole_timestamps_and_trains_the_cross_coin_model(art, tmp_path):  # noqa: F811
    import numpy as np

    from nig_timenet_torch.core.schema import TS_COL
    from nig_timenet_torch.trainer.groups import row_groups
    from nig_timenet_torch.workflow.flat_run import time_ids

    over = {"split.cross_section": True, "split.max_rows": 60, "evaluation.battery.enabled": False,
            "model.overrides": {**RunSettings(run_dir="x").model.overrides, "cross_coin_layers": 1}}
    r = steps.build(steps.prepare(settings(art, tmp_path, **over), tmp_path / "out"))
    times = np.asarray(r.dataset["last_candles"])[:, TS_COL].astype(np.int64)
    plain = steps.prepare(settings(art, tmp_path), None)
    for stage in ("train", "val", "test"):
        t = times[r.idx[stage]]
        assert (np.diff(t) >= 0).all()                                   # time-major
        full = times[plain.idx[stage]]                                   # every kept timestamp is kept whole
        assert all((t == u).sum() == (full == u).sum() for u in np.unique(t))
    x = r.x["train"]
    assert x.shape[2] == plain.x["train"].shape[2] + 1 and r.trainer.group_channel
    assert np.array_equal(row_groups(x).numpy(), time_ids(r.dataset, r.idx["train"]))
    assert hasattr(r.trainer.model, "cross_coin")
    steps.train(r)
    rep = steps.test_step(r)
    assert rep["n_rows"] == len(r.idx["test"]) and r.trainer.model.cross_coin.last_attention_rows > 0


def test_top_coins_keeps_the_coins_with_the_most_train_rows_in_every_split(art, tmp_path):  # noqa: F811
    import numpy as np

    from nig_timenet_torch.workflow.flat_run import row_coins

    full = steps.prepare(settings(art, tmp_path), None)
    top = steps.prepare(settings(art, tmp_path, **{"split.top_coins": 2}), None)
    names, counts = np.unique(row_coins(full.dataset, full.idx["train"]).astype(str), return_counts=True)
    kept = set(row_coins(top.dataset, top.idx["train"]).astype(str))
    assert len(kept) == 2 and min(counts[np.isin(names, list(kept))]) >= np.sort(counts)[-2]
    for stage in ("val", "test"):
        assert set(row_coins(top.dataset, top.idx[stage]).astype(str)) <= kept
    with pytest.raises(ValueError, match="top_coins"):
        updated(RunSettings(run_dir="x"), {"split.top_coins": 0})


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_rank_ic_selection_metric_reads_the_timestamps_on_a_cross_section_run(art, tmp_path):  # noqa: F811
    over = {"split.cross_section": True, "train.selection_metric": "val_rank_ic_reg", "train.epochs": 2,
            "evaluation.battery.enabled": False,
            "model.overrides": {**RunSettings(run_dir="x").model.overrides, "cross_input": "relative"}}
    r = steps.train(steps.build(steps.prepare(settings(art, tmp_path, **over), tmp_path / "out")))
    vals = [e["val_selection_metric"] for e in r.result.history]
    assert all(-1.0 <= v <= 1.0 for v in vals) and r.result.best_value == max(vals)


@pytest.mark.slow  # rule E3: fast suite under 100 s on CI (owner 2026-11-19); still runs in CI
def test_staged_run_through_the_run_steps(art, tmp_path):  # noqa: F811
    """ST1: ``train.staged`` set -> run_all trains through train_staged (the one Trainer), the summary carries the
    per-stage table, restore() re-reads the folder; unset -> the plain loop (switch off = today's behaviour)."""
    from nig_timenet_torch.trainer.staged import StageSettings
    st = StageSettings(start_share=0.5, eval_every=2, step_cap_epochs=2, warmup_steps=2, bn_refresh_steps=2, k=2,
                       probe_rows=16)
    s = settings(art, tmp_path, **{"train.staged": st, "evaluation.battery.enabled": False})
    out = tmp_path / "out"
    r = steps.run_all(s, out)
    summ = steps.write_summary(r)
    assert [t["rows"] for t in summ["stages"]] == [len(r.idx["train"]) // 2, len(r.idx["train"])]
    assert all("independent_labels" in t and "rank_ic" in t for t in summ["stages"])
    assert summ["staged"]["total_steps"] == sum(t["steps"] for t in summ["stages"])
    assert (out / "test_report.json").is_file() and (out / "best.pt").is_file()
    again = steps.restore(steps.build(steps.prepare(s, tmp_path / "out2")))
    assert again.result.best_epoch == r.result.best_epoch
    assert steps.write_summary(r)["epochs_done"] == len(r.result.history)
    plain = steps.run_all(settings(art, tmp_path / "other", **{"evaluation.battery.enabled": False}), None)
    assert "stages" not in plain.extra and plain.settings.train.staged is None
    with pytest.raises(ValueError, match="staged"):
        steps.train_staged(steps.build(steps.prepare(settings(art, tmp_path / "x"))))


def _stop_at(epoch):
    def on_epoch(row):
        if row["epoch"] == epoch:   # the stop button: fit calls on_epoch BEFORE it saves that epoch
            raise KeyboardInterrupt
    return on_epoch


def _interrupted_run(art, tmp_path, stop_epoch=3, **kw):  # noqa: F811
    s = updated(settings(art, tmp_path), {"train.epochs": 3, "train.early_stop.patience": 5})
    run = steps.build(steps.prepare(s, tmp_path / "out"))
    return s, run, steps.train(run, on_epoch=_stop_at(stop_epoch), **kw)


def test_on_interrupt_last_keeps_the_weights_of_the_last_finished_epoch(art, tmp_path):  # noqa: F811
    """A stop during epoch 3: the model holds checkpoint.pt (epoch 2), result is set (stopped early) and the later
    steps run on it."""
    s, run, _ = _interrupted_run(art, tmp_path, on_interrupt="last")
    ckpt = checkpoint.load_checkpoint(Path(s.run_dir))
    w = run.trainer.model.state_dict()
    assert all(torch.equal(w[k], v) for k, v in ckpt["model"].items())
    assert run.result.epochs_done == 2 and not run.result.stopped_early and not run.result.finished
    assert not run.result.restored_best
    assert (tmp_path / "out" / checkpoint.BEST).is_file()   # best weights copied to out like a normal finish
    assert steps.test_step(run)["n_rows"] > 0


def test_on_interrupt_best_keeps_the_best_epoch_weights(art, tmp_path):  # noqa: F811
    s, run, _ = _interrupted_run(art, tmp_path, on_interrupt="best")
    best = checkpoint.load_best(Path(s.run_dir))
    w = run.trainer.model.state_dict()
    assert all(torch.equal(w[k], v) for k, v in best.items())
    assert run.result.epochs_done == 2 and not run.result.stopped_early and not run.result.finished
    assert run.result.restored_best


def test_on_interrupt_none_propagates_and_a_stop_before_the_first_epoch_is_reraised(art, tmp_path):  # noqa: F811
    with pytest.raises(KeyboardInterrupt):
        _interrupted_run(art, tmp_path / "a")
    with pytest.raises(KeyboardInterrupt, match="no epoch was saved"):
        _interrupted_run(art, tmp_path / "b", stop_epoch=1, on_interrupt="last")
    s = settings(art, tmp_path / "c")
    with pytest.raises(ValueError, match="on_interrupt must be"):
        steps.train(steps.build(steps.prepare(s, tmp_path / "c" / "out")), on_interrupt="newest")


def test_staged_on_interrupt_keeps_the_last_saved_evaluation_state(art, tmp_path):  # noqa: F811
    from nig_timenet_torch.trainer.staged import StageSettings
    st = StageSettings(start_share=0.5, eval_every=2, step_cap_epochs=2, warmup_steps=2, bn_refresh_steps=2, k=2,
                       probe_rows=16)
    s = settings(art, tmp_path, **{"train.staged": st})
    seen = []

    def stop_on_second_eval(row):
        seen.append(row)
        if len(seen) == 2:
            raise KeyboardInterrupt

    run = steps.build(steps.prepare(s, tmp_path / "out"))
    with pytest.raises(KeyboardInterrupt):
        steps.train_staged(run, on_eval=stop_on_second_eval)
    run = steps.build(steps.prepare(updated(s, {"run_dir": str(tmp_path / "run2")}), tmp_path / "out2"))
    seen.clear()
    steps.train_staged(run, on_eval=stop_on_second_eval, on_interrupt="last")
    assert not run.result.finished and run.result.epochs_done >= 1
    assert steps.test_step(run)["n_rows"] > 0
