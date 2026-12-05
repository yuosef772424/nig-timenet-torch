"""Quality-control checks of the raw store: one boolean mask per check, True = the bar is suspect.

PURPOSE:  The QC_CHECKS registry. A check is `fn(cols, params, base_ms) -> np.ndarray[bool]` over ONE coin's sorted,
          de-duplicated columns (dict of RAW_COLUMNS arrays, `ts` in UTC ms, `base_ms` = the base bar length in ms);
          the mask has the coin's row count. The build stores every catalog check as `qc/<name>.npy` and counts it
          in the QC report; the index skips masked bars through a filter (P4), so the decision stays visible.
TAGS:     qc, QC_CHECKS registry, data quality, stale bars, dead coins, gaps, ohlc consistency, mask, component
PITFALLS: a check marks, it never drops or edits a bar; it may look at the WHOLE history of the coin (a dataset
          cleaning decision, never a model input); declarations: `description`.
"""

from nig_timenet_torch.core.components import ComponentRegistry

__all__ = ["QC_CHECKS"]

QC_CHECKS = ComponentRegistry("qc_check", required=("description",))
