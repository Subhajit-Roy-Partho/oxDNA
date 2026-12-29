"""End-to-end: window-exchange runs of the double well through assess_cell and the gate evaluator."""
import numpy as np
import pytest

from enh_diag import assess, toy
from enh_diag.committor import ts_slice_test
from enh_diag.gates import CALIBRATED_THRESHOLDS, format_report

CENTERS = np.arange(-1.5, 1.501, 0.25)
KAPPA = 30.0
EDGES = np.arange(-2.0, 2.0001, 0.1)


def make_cell(kernel="per_move", swap_rule="correct", v0=6.0, n_blocks=5000, steps=30, controls=True):
    well = toy.DoubleWell(v0=v0)
    sets = []
    seed = 10
    for side, x0 in (("folded", 1.0), ("unfolded", -1.0)):
        for rep in range(2):
            seed += 1
            log, _ = toy.window_exchange(well, CENTERS, KAPPA, n_blocks, steps, seed=seed, kernel=kernel, swap_rule=swap_rule, x0=x0)
            sets.append(assess.UmbrellaSet("%s%d" % (side, rep + 1), side, seed, log))
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.15, 0.15, 200)
    k = rng.binomial(100, well.committor_ab(x, -0.9, 0.9))
    return assess.UmbrellaCell(
        sets=sets, bias_u=toy.harmonic_u(CENTERS, KAPPA), edges=EDGES, q_fold=0.0, q_fold_from_structure=True,
        lo=-0.9, hi=0.9, dg_offsets=(-0.2, 0.0, 0.2), committor=ts_slice_test(k, 100),
        controls=dict(known_answer_reproduced=True, wrong_rule_detected=True) if controls else None)


@pytest.fixture(scope="module")
def good():
    return assess.assess_cell(make_cell(), n_boot=100)


def test_good_run_with_plan_literal_thresholds_fails_only_by_multiplicity(good):
    """Stationary data, correct rule.  The plan-literal E2 threshold (half-drift z <= 1 in EVERY window) rejects stationary
    windows by construction (a z of 1 is one sigma); E1 (z <= 2 in 90 % of windows), E3 and E4 (every bin / every mean) are
    also exposed to multiplicity: see PROTOCOL Amendments.  The gates that do not suffer from it (E5, E6, E7, E8) pass."""
    n_e2 = 0
    for lab, s in good["sets"].items():
        v = s["verdict"]
        assert set(v["summary"]["failed"]) <= {"E1", "E2", "E3", "E4"}, (lab, format_report(v))
        n_e2 += v["E2"]["passed"] is False
        assert v["E5"]["passed"] and v["E6"]["passed"] and v["E7"]["passed"] and v["E8"]["passed"], (lab, format_report(v))
    assert n_e2 >= 1


def test_good_run_passes_everything_with_the_calibrated_drift_threshold():
    cell = make_cell()
    out = assess.assess_cell(cell, n_boot=100, thresholds=CALIBRATED_THRESHOLDS)
    for lab, s in out["sets"].items():
        assert s["verdict"]["summary"]["all_pass"], (lab, format_report(s["verdict"]))
    assert out["cell"]["converged"]
    dgs = [v for v in out["cell"]["delta_g"].values()]
    assert max(abs(d) for d in dgs) < 0.1                       # symmetric double well: delta-G(x>0) = 0


def test_negative_control_block_filter_kernel_is_caught():
    cell = make_cell(kernel="block_filter", v0=10.0, n_blocks=1500, steps=100)
    out = assess.assess_cell(cell, n_boot=50, thresholds=CALIBRATED_THRESHOLDS)
    for lab, s in out["sets"].items():
        v = s["verdict"]
        assert not v["summary"]["all_pass"]
        assert v["E1"]["passed"] is False                      # the two sides disagree: they never cross
        assert v["E8"]["passed"] is False                      # no coordinate-space round trips
    assert not out["cell"]["converged"]


def test_negative_control_wrong_swap_rule_fails_e8_through_the_rule_check():
    cell = make_cell(swap_rule="sign_flip", n_blocks=3000)
    out = assess.assess_cell(cell, n_boot=50, thresholds=CALIBRATED_THRESHOLDS)
    for lab, s in out["sets"].items():
        assert s["results"]["e8"]["rule_ok"] is False
        assert s["verdict"]["E8"]["passed"] is False
