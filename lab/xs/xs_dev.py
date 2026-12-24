"""Round MASTER-DEV: MASTER with ONE part taken out, trained by ``xs_master.py`` and by nothing else.
``python lab/xs/xs_dev.py nocoins|nogate ROOT OUT [options of xs_master.py]`` writes OUT/<arm>/{early,judged}/master_s*:
``xs_ens.py ROOT OUT/<arm>`` reads an arm by the registered rules.

- ``nocoins``: no attention between the coins of a day; each coin is scored without the others.
- ``nogate``: the market gate does not weight the features (every weight is 1, the mean of the official gate)."""
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402

ARMS = ("nocoins", "nogate")


def alone(self, x: torch.Tensor) -> torch.Tensor:
    """The official SAttention.forward with nothing heard from the coins of the day: the attention adds zero and every
    other layer is the official one. (Listening to itself only was tried first: the official dropout then falls on the
    coin's own value, and the planted signal is learned at half the speed.)"""
    x = self.norm2(self.norm1(x))
    return x + self.ffn(x)


class Open(torch.nn.Module):
    """A gate that lets every feature through with weight 1."""

    def __init__(self, features: int):
        super().__init__()
        self.features = features

    def forward(self, market: torch.Tensor) -> torch.Tensor:
        return market.new_ones(len(market), self.features)


def variant(net: torch.nn.Module, arm: str) -> torch.nn.Module:
    """The official module without one part. The other parts keep the initial weights the same seed gives the whole
    module. To score saved weights of an arm, build the net, call this, then load them."""
    if arm == "nocoins":
        net.layers[3].forward = types.MethodType(alone, net.layers[3])
    elif arm == "nogate":
        net.feature_gate = Open(net.gate_input_start_index)
    else:
        raise ValueError(f"unknown arm {arm!r}; known {ARMS}")
    return net


def install(arm: str) -> None:
    """``from master import MASTER`` gives the arm from now on. The official module is left alone: its class looks
    its own name up there."""
    from master import MASTER
    sys.modules["master"] = types.SimpleNamespace(MASTER=lambda *a, **k: variant(MASTER(*a, **k), arm))


def main() -> None:
    arm, root, out, *rest = sys.argv[1:]
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; known {ARMS}")
    xs_official.fetch("master", root)
    install(arm)                                                   # xs_master.main builds its net from this name
    sys.argv = [sys.argv[0], root, str(Path(out) / arm / ("early" if "--early" in rest else "judged")), *rest]
    M.main()


if __name__ == "__main__":
    main()
