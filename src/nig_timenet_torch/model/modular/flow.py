"""Flow: the named-tensor container of the modular model

PURPOSE: The one container every stage of the modular model reads from and writes to, like Bars in the data
    processor; a missing name raises naming the requesting stage.
TAGS: flow, named tensors, stages, modular model, probe points
PITFALLS: a name is written once (put raises on overwrite); get lists the available names so a wrong `reads` entry
    is found at the stage that asked for it.
"""

import torch

__all__ = ["Flow"]


class Flow:
    """``put(name, t)`` writes once, ``get(name, stage)`` reads, ``names()`` lists in write order."""

    def __init__(self) -> None:
        self._t: dict[str, torch.Tensor] = {}

    def put(self, name: str, t: torch.Tensor) -> None:
        if name in self._t:
            raise KeyError(f"Flow: {name!r} is already written (a stage may not overwrite a name); have {self.names()}")
        self._t[name] = t

    def get(self, name: str, stage: str) -> torch.Tensor:
        if name not in self._t:
            raise KeyError(f"stage {stage!r} reads {name!r}, which no earlier stage wrote; available: {self.names()}")
        return self._t[name]

    def names(self) -> list[str]:
        return list(self._t)

    def __contains__(self, name: object) -> bool:
        return name in self._t

    def __len__(self) -> int:
        return len(self._t)
