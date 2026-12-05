"""fisher: Fisher transform (pandas_ta_classic) of length w and its signal.

PURPOSE:  Column `fisher`: FISHERT_w_1 and FISHERTs_w_1 from pandas_ta_classic `fisher`.
TAGS:     column, custom feature, fisher, fisher transform, oscillator, past, component
PITFALLS: NaN until the indicator has enough bars; unbounded in theory.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class FisherParams:
    window: int = 9


def _outputs(p: FisherParams) -> tuple[str, ...]:
    return (f"FISHERT_{p.window}_1", f"FISHERTs_{p.window}_1")


@COLUMNS.register("fisher", params=FisherParams,
                  description="Fisher transform (pandas_ta_classic) of length w and its signal",
                  outputs=_outputs, kinds=lambda p: ("osc_signed", "osc_signed"),
                  warmup=lambda p: p.window + 1, look="past")
def fisher(bars: Bars, p: FisherParams) -> np.ndarray:
    return column_math.run_family(
        "fisher", bars, _outputs(p), fisher_windows=(p.window,))
