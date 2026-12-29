import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = str(Path(__file__).resolve().parents[2])
if UTILS not in sys.path:
    sys.path.insert(0, UTILS)


def ar1(n, phi, seed, burn=200):
    """Stationary AR(1) with unit innovations; true integrated autocorrelation time (1 + phi) / (1 - phi)."""
    r = np.random.default_rng(seed)
    e = r.standard_normal(n + burn)
    x = np.empty(n + burn)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n + burn):
        x[i] = phi * x[i - 1] + e[i]
    return x[burn:]


def tau_ar1(phi):
    return (1 + phi) / (1 - phi)


@pytest.fixture
def make_ar1():
    return ar1
