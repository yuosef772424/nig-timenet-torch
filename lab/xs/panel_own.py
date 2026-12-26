"""Round LOSS080, part G: ``jobs.rolling`` with two more loss kinds: ``own`` = MANY's own-move term in the place of the rank term, ``rank_ic_own`` = both (``lab/xs/xs_loss.abs_mse``: squared error against the coin's
own move in units of 10 %, the market left in). ``PYTHONPATH=src:lab/xs python lab/xs/panel_own.py --config C --out O --max-minutes M`` (the config names the kind)."""
import sys

import xs_loss

from nig_timenet_torch.jobs import rolling
from nig_timenet_torch.trainer import cross_section_loss as X


def own(mu, y, gid):
    return xs_loss.abs_mse(mu / xs_loss.ABS_UNIT, y, gid)


def rank_and_own(mu, y, gid):
    return X.CROSS_SECTION_LOSSES["rank_ic"](mu, y, gid) + own(mu, y, gid)


X.CROSS_SECTION_LOSSES.update(own=own, rank_ic_own=rank_and_own)

if __name__ == "__main__":
    sys.exit(rolling.main())
