"""The data contract: every provider returns the same bundle shape, and a bad bundle names its own problem."""

import dataclasses

import pytest
import torch

from nig_timenet_torch.experiment import (
    DATA_PROVIDERS,
    ArrayDataProvider,
    DataContractError,
    DatasetBundle,
    SplitData,
    validate_bundle,
)
from nig_timenet_torch.workflow.settings import LoaderSettings, SplitSettings
from tests.experiment.contract_checks import check_data_provider
from tests.experiment.helpers import make_bundle, make_run


def test_the_default_array_bundle_passes_and_is_registered():
    bundle = make_bundle()
    validate_bundle(bundle)
    assert DATA_PROVIDERS.get("arrays").name == "arrays"
    loaded = check_data_provider(DATA_PROVIDERS.get("arrays"), {"bundle": bundle})
    assert loaded.target_keys == bundle.target_keys and loaded.seq_len == bundle.seq_len


def test_a_bad_shape_names_the_split_and_the_expected_shape():
    good = make_bundle()
    bad = DatasetBundle(train=SplitData(good.train.x[0], good.train.y), val=good.val,
                        price_targets=good.price_targets, feature_names=good.feature_names,
                        timeframes=good.timeframes, base_tf=good.base_tf, normalization=good.normalization,
                        source=good.source)
    try:
        validate_bundle(bad)
    except DataContractError as err:
        assert "train.x must have shape (rows, seq_len, features)" in str(err)
    else:
        raise AssertionError("a 2-D input was accepted")


def test_a_bad_label_row_count_and_dtype_are_both_reported():
    good = make_bundle()
    y = dict(good.train.y)
    first = next(iter(y))
    y[first] = y[first][:-1].double()
    bad = DatasetBundle(train=SplitData(good.train.x, y), val=good.val, price_targets=good.price_targets,
                        feature_names=good.feature_names, timeframes=good.timeframes, base_tf=good.base_tf,
                        normalization=good.normalization, source=good.source)
    try:
        validate_bundle(bad)
    except DataContractError as err:
        text = str(err)
        assert "rows" in text and "float32" in text
    else:
        raise AssertionError("a wrong label row count/dtype was accepted")


def test_non_finite_inputs_and_unnamed_channels_are_reported():
    good = make_bundle()
    x = good.train.x.clone()
    x[0, 0, 0] = float("nan")
    bad = DatasetBundle(train=SplitData(x, good.train.y), val=good.val, price_targets=good.price_targets,
                        feature_names=(), timeframes=(), base_tf="", normalization="", source=good.source)
    try:
        validate_bundle(bad)
    except DataContractError as err:
        text = str(err)
        assert "NaN or inf" in text and "feature_names" in text and "base_tf" in text and "normalization" in text
    else:
        raise AssertionError("a NaN input and missing metadata were accepted")


def test_an_empty_bundle_is_refused_with_a_readable_message():
    with pytest.raises(ValueError, match="DatasetBundle"):
        ArrayDataProvider().load({})


def test_the_artifact_provider_reads_the_existing_fixture_unchanged(tmp_path, art):
    run = make_run(tmp_path)
    run = dataclasses.replace(run, data=LoaderSettings(name=str(art)), split=SplitSettings(max_rows=32))
    bundle = check_data_provider(DATA_PROVIDERS.get("artifact"), {"run": run})
    assert bundle.source.startswith("artifact:") and bundle.seq_len > 0 and bundle.n_features > 0
    assert set(bundle.price_targets) == {"high", "low", "close"}
    assert bundle.train.x.dtype == torch.float32 and bundle.train.x.device.type == "cpu"

