"""channel_fit: train a Trainer on the roles of a DataChannel (the channel replaces the x / y tensors of a run).

PURPOSE:  `fit_on_channel(trainer, channel, settings, label_map, ...)`: fits the channel's normaliser on the train
          role, then runs `Trainer.fit` with the batches of the train and val roles read from the channel (P8a).
TAGS:     channel fit, data channel, trainer, train val roles, label map, fit normaliser, store channel, P8
PITFALLS: the roles are named by `train_role` / `val_role` (default "train" / "val") in `channel.index().roles`; the
          normaliser is fitted on the TRAIN rows only, before any batch is read; `label_map` renames channel labels
          into the trainer's label keys; fit keywords (run_dir, identity, ...) pass through unchanged.
"""

from collections.abc import Mapping

from nig_timenet_torch.trainer.channel_batches import channel_rows
from nig_timenet_torch.trainer.trainer import FitResult, FitSettings, Trainer

__all__ = ["fit_on_channel"]


def fit_on_channel(trainer: Trainer, channel, settings: FitSettings, label_map: Mapping[str, str] | None = None, *,
                   train_role: str = "train", val_role: str = "val", **fit_kwargs) -> FitResult:
    """Fit the channel's normaliser on `train_role`, then ``trainer.fit`` on the channel's two roles."""
    index = channel.index()
    channel.fit(index.role(train_role))
    train = channel_rows(channel, index.roles[train_role], label_map)
    val = channel_rows(channel, index.roles[val_role], label_map)
    return trainer.fit(*train, *val, settings, **fit_kwargs)
