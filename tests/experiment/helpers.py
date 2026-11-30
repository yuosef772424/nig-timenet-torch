"""Shared in-memory bundle and RunSettings helpers of the experiment contract tests."""

import torch

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.experiment import DatasetBundle, SplitData
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.workflow.settings import LoaderSettings, RunSettings, SplitSettings, TrainSettings

SEQ_LEN, N_FEATURES, N_TRAIN, N_VAL = 4, 3, 8, 4


def make_bundle(seed: int = 0, *, seq_len: int = SEQ_LEN, n_features: int = N_FEATURES,
                targets: tuple[str, ...] = tuple(TARGET_COLUMNS), n_train: int = N_TRAIN,
                n_val: int = N_VAL) -> DatasetBundle:
    g = torch.Generator().manual_seed(seed)
    keys = [f"y_{t}_{k}" for t in targets for k in ("reg", "class")]
    train = SplitData(torch.randn(n_train, seq_len, n_features, generator=g),
                      {k: torch.randn(n_train, generator=g) for k in keys})
    val = SplitData(torch.randn(n_val, seq_len, n_features, generator=g),
                    {k: torch.randn(n_val, generator=g) for k in keys})
    return DatasetBundle(train=train, val=val, price_targets=targets,
                         feature_names=tuple(f"f{i}" for i in range(n_features)), timeframes=("1h",),
                         base_tf="1h", normalization="test/none", source="tests")


def make_run(tmp_path, *, model: str = "tiny_mlp", epochs: int = 1) -> RunSettings:
    overrides = {"hidden": 8} if model == "tiny_mlp" else {
        "d_model": 8, "num_layers": 1, "num_heads": 2, "num_kv_heads": 1, "head_hidden": 8,
        "class_head_hidden": 4, "dropout": 0.0,
    }
    return RunSettings(run_dir=str(tmp_path), data=LoaderSettings(name="unused"), split=SplitSettings(),
                       model=ModelSettings(model, overrides), train=TrainSettings(epochs=epochs, batch_size=4, seed=0))
