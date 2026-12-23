"""PURPOSE: The designs a run may still use although a measurement speaks against them: one row per design (when it is
    on, the evidence, the option that repairs it), printed when the run is built and kept in its summary.
TAGS: design warnings, known faults, blind audit, branched trunk, relative label, traded head, selection metric
PITFALLS: a warning changes nothing in the run, and the defaults stay as they are until a decision record changes them;
    a repair that finds planted signals has not been shown to pay on real data (docs/results/direct-001.md). A row
    leaves this file when its default changes (new rounds start from docs/jobs/template-rolling-direct.json).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from nig_timenet_torch.model.modular.settings import ModularSettings
from nig_timenet_torch.trainer.objectives import SCALED, TERM_DEFAULTS
from nig_timenet_torch.trainer.selection_metric import reads_decision_head
from nig_timenet_torch.workflow.settings import RunSettings, TrainSettings

__all__ = ["DESIGN_WARNINGS", "DesignWarning", "design_warnings", "report"]

AUDIT = "docs/audit/2026-12-22-blind-audit/REPORT.md"


@dataclass(frozen=True)
class DesignWarning:
    name: str
    applies: Callable[[RunSettings, ModularSettings | None, int], bool]   # (run settings, model settings, window bars)
    says: str
    instead: str
    evidence: str


def _branched(s: RunSettings) -> bool:
    return s.train.objectives != TrainSettings.objectives


def _trunk_has_no_direction_gradient(s: RunSettings, m: ModularSettings | None, window: int) -> bool:
    if not _branched(s) or m is None or s.train.trunk_joins:
        return False
    towers = [m.towers.mean, m.towers.classification] + ([m.towers.decision] if m.heads.decision else [])
    return all(t.trunk_grad == 0.0 for t in towers) and m.stem.tail_bars < window


def _market_left_in_the_label(s: RunSettings, _m, _window) -> bool:
    return any(o.get("relative") not in (None, False, SCALED) and o.get("risk_scaled")
               for o in (s.train.target_options or {}).values())


def _trades_on_a_head(s: RunSettings, m: ModularSettings | None) -> bool:
    return _branched(s) and m is not None and m.heads.decision


def _payoff_on_the_raw_move(s: RunSettings, m, _window) -> bool:
    given = s.train.decision_options or {}
    terms = [{**TERM_DEFAULTS[t], **(given.get(t) or {})} for t in s.train.decision_loss.split("+")]
    return _trades_on_a_head(s, m) and s.split.cross_section and not any(t.get("relative") for t in terms)


def _epoch_chosen_on_another_head(s: RunSettings, m, _window) -> bool:
    return _trades_on_a_head(s, m) and not reads_decision_head(s.train.selection_metric)


DESIGN_WARNINGS = (
    DesignWarning("trunk_without_direction", _trunk_has_no_direction_gradient,
                  "no direction loss reaches the stem or the trunk (most of the parameters): the towers see a "
                  "volatility code and the last stem.tail_bars bars, and a planted signal 12 bars back was recovered "
                  "at 0.05 where a ridge reached 0.41",
                  "model preset 'direct' (every tower reads the whole window)", f"{AUDIT} finding 6; B-097"),
    DesignWarning("market_in_relative_label", _market_left_in_the_label,
                  "target_options relative: true takes the mean off before it divides by risk, so (beta - 1) x market "
                  "stays in the label: 19 % of its variance",
                  "relative: 'scaled' (divide, then take the mean off: 2 %)", f"{AUDIT} finding 2"),
    DesignWarning("payoff_on_raw_move", _payoff_on_the_raw_move,
                  "the decision head is paid on the coin's raw move, 59 % of which is the market at 5 bars, while a "
                  "cross-section book trades the difference between coins",
                  "decision_options payoff relative: 'scaled' with risk_scaled", f"{AUDIT} finding 1"),
    DesignWarning("epoch_on_another_head", _epoch_chosen_on_another_head,
                  "the best epoch is picked on heads the decision head shares no direction-trained parameter with: "
                  "over the epochs the two validation curves correlated at -0.84, -0.12 and -0.73 (3 seeds)",
                  "trade the close mean and select on val_rank_ic_close_path, or select on val_decision_loss",
                  f"{AUDIT} finding 3"),
)


def design_warnings(settings: RunSettings, model_settings: ModularSettings | None, window: int) -> list[DesignWarning]:
    """The rows that apply to a run; ``model_settings`` is None for a model that is not modular."""
    return [w for w in DESIGN_WARNINGS if w.applies(settings, model_settings, window)]


#: names already printed by this process (a rolling study builds one run per fold and seed)
_PRINTED: set[str] = set()


def report(settings: RunSettings, model, window: int) -> list[str]:
    """Print each warning once per process; returns the names for the run summary."""
    m = getattr(model, "settings", None)
    found = design_warnings(settings, m if isinstance(m, ModularSettings) else None, window)
    for w in found:
        if w.name not in _PRINTED:
            _PRINTED.add(w.name)
            print(f"DESIGN WARNING {w.name}: {w.says}. Instead: {w.instead}. Evidence: {w.evidence}", flush=True)
    return [w.name for w in found]
