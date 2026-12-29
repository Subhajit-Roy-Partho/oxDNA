import numpy as np

from enh_diag import committor as cm
from enh_diag import toy


def test_ts_slice_good_coordinate_passes_and_bimodal_fails():
    rng = np.random.default_rng(0)
    good = rng.binomial(100, np.clip(rng.normal(0.5, 0.1, 300), 0, 1))
    r = cm.ts_slice_test(good, 100)
    assert r["adequate"] and abs(r["mean"] - 0.5) < 0.05 and r["true_variance"] < 0.04
    bad = rng.binomial(100, rng.choice([0.05, 0.95], 300))             # two basins mixed on the isosurface
    rb = cm.ts_slice_test(bad, 100)
    assert not rb["adequate"] and rb["true_variance"] > 0.15 and rb["fraction_extreme"] > 0.9


def test_ts_slice_requires_enough_shots():
    rng = np.random.default_rng(1)
    k = rng.binomial(20, 0.5, 100)
    r = cm.ts_slice_test(k, 20)
    assert not r["shots_ok"] and not r["adequate"]


def test_flatness_test():
    rng = np.random.default_rng(2)
    flat = rng.binomial(100, rng.random(600))
    assert cm.flatness_test(flat, 100)["adequate"]
    peaked = rng.binomial(100, np.clip(rng.normal(0.5, 0.05, 600), 0, 1))
    assert not cm.flatness_test(peaked, 100)["adequate"]


def test_bic_screening_selects_true_coordinate_over_decoys():
    rng = np.random.default_rng(3)
    q1, q2, q3 = rng.normal(size=(3, 400))
    pb = 0.5 * (1 + np.tanh(1.5 * q1))
    k = rng.binomial(50, pb)
    sc = cm.bic_screening(np.c_[q1, q2, q3], k, 50, names=["q1", "q2", "q3"])
    assert sc["best"]["subset"] == ["q1"] and sc["informative"] and sc["delta_bic_vs_null"] > 100
    assert cm.coordinate_adequate(["q1"], sc) and not cm.coordinate_adequate(["q2"], sc)
    # negative control: outcomes independent of all candidates -> nothing informative
    k0 = rng.binomial(50, 0.5, 400)
    sc0 = cm.bic_screening(np.c_[q1, q2, q3], k0, 50)
    assert not sc0["informative"]


def test_exact_committor_of_the_double_well_makes_x_an_adequate_coordinate():
    w = toy.DoubleWell(v0=5.0)
    rng = np.random.default_rng(4)
    x = rng.uniform(-0.15, 0.15, 300)                           # transition-state slice of the true coordinate
    pb = w.committor_ab(x, -0.9, 0.9)
    k = rng.binomial(100, pb)
    assert cm.ts_slice_test(k, 100)["adequate"]
    decoy = rng.normal(size=300)                               # a coordinate orthogonal to the dynamics
    sc = cm.bic_screening(np.c_[x, decoy], k, 100, names=["x", "decoy"])
    assert "decoy" not in sc["best"]["subset"]
    # shooting from a slice of a BAD coordinate (positions near the well bottoms mixed): bimodal committor
    xb = np.where(rng.random(300) < 0.5, -1.0, 1.0) + 0.1 * rng.normal(size=300)
    kb = rng.binomial(100, w.committor_ab(np.clip(xb, -0.9, 0.9), -0.9, 0.9))
    assert not cm.ts_slice_test(kb, 100)["adequate"]
