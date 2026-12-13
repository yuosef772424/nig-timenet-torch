"""The CSCV reader of Round PBO: noise columns give a PBO near 0.5, one drifting column gives a PBO near 0."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/audit/2026-12-06-mx-real-4h/readers"))
from pbo import cscv  # noqa: E402


def pbo(m):
    _, _, w, _ = cscv(m)
    return float(np.mean(np.log(w / (1 - w)) <= 0))


def test_noise_and_drift():
    noise = np.random.default_rng(0).normal(0, 0.01, (480, 30))
    drift = noise.copy()
    drift[:, 3] += 0.01
    assert 0.35 < pbo(noise) < 0.65
    assert pbo(drift) < 0.05
