import numpy as np
import pytest

from enh_diag import exchange as ex
from enh_diag import freeenergy as fe
from enh_diag import toy


def test_reconstruction_of_swaps_from_assignment():
    # 3 windows; block 0 offers pair (0,1), block 1 pair (1,2); swap (0,1) accepted, (1,2) rejected
    x = np.zeros((2, 3))
    assign = np.array([[1, 0, 2], [1, 0, 2]])
    log = ex.ExchangeLog(x, assign)
    assert log.attempted().tolist() == [[True, False], [False, True]]
    assert log.accepted().tolist() == [[True, False], [False, False]]
    sa = ex.swap_acceptance(log)
    assert sa["per_pair"] == [1.0, 0.0]


def test_replica_series_and_label_path():
    x = np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]])
    assign = np.array([[1, 0, 2], [1, 2, 0]])
    log = ex.ExchangeLog(x, assign)
    qr = log.replica_series()
    assert qr[0].tolist() == [10.0, 20.0, 30.0]          # identity before block 0
    assert qr[1].tolist() == [21.0, 11.0, 31.0]          # replica 1 was in window 0, replica 0 in window 1 before block 1
    path = log.replica_window_path()
    assert path[0].tolist() == [1, 0, 2] and path[1].tolist() == [2, 0, 1]


def test_round_trip_counting_and_burn_in():
    s = [0, 10, 0, 10, 0, 5, 10, 0]
    assert ex.count_round_trips(s, 1, 9) == 3
    assert ex.count_round_trips(s, 1, 9, burn=3) == 1       # excursions that started before the burn-in do not count
    assert ex.count_round_trips(s, 1, 9, burn=5) == 0
    assert ex.count_round_trips([5, 5, 5], 1, 9) == 0
    assert ex.count_traversals([0, 10, 0, 10], 1, 9) == 3


@pytest.fixture(scope="module")
def good_run():
    well = toy.DoubleWell(v0=6.0)
    centers = np.arange(-1.6, 1.601, 0.2)
    log, stats = toy.window_exchange(well, centers, 20.0, 3000, 30, seed=3)
    return well, centers, log, stats


def test_acceptance_reconstruction_matches_sampler(good_run):
    well, centers, log, stats = good_run
    rec = ex.swap_acceptance(log, 0)["per_pair"]
    assert np.allclose(rec, stats["swap_acceptance"], atol=1e-12)


def test_swap_rule_check_passes_for_correct_rule(good_run):
    well, centers, log, stats = good_run
    r = ex.swap_rule_check(log, toy.harmonic_u(centers, 20.0), burn=200)
    assert r["rule_ok"] and abs(r["z"]) < 3 and r["relative_gap"] < 0.02


@pytest.mark.parametrize("rule", ["always", "sign_flip", "half"])
def test_negative_control_wrong_swap_rule_is_detected(rule):
    well = toy.DoubleWell(v0=6.0)
    centers = np.arange(-1.6, 1.601, 0.2)
    log, _ = toy.window_exchange(well, centers, 20.0, 3000, 30, seed=3, swap_rule=rule)
    r = ex.swap_rule_check(log, toy.harmonic_u(centers, 20.0), burn=200)
    assert not r["rule_ok"] and abs(r["z"]) > 10


def test_round_trips_in_coordinate_space_for_good_sampler(good_run):
    well, centers, log, stats = good_run
    rt = ex.round_trips_coordinate(log, -0.9, 0.9, burn=200)
    assert rt["min"] >= 2 and rt["replicas_visiting_both"] == centers.size
    rl = ex.round_trips_label(log, 200)
    assert rl["total"] > 20


def test_wham_of_exchange_run_recovers_analytic_profile(good_run):
    well, centers, log, stats = good_run
    edges = np.arange(-2.0, 2.0001, 0.1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges, log.x[200:], side="right") - 1, 0, cen.size - 1)
    counts = np.array([np.bincount(idx[:, k], minlength=cen.size) for k in range(centers.size)], float)
    r = fe.wham(counts, fe.harmonic_bias(centers, 20.0, cen))
    p_true = well.p_bins(edges)
    m = p_true > 2e-3
    err = np.log(r.p[m] / p_true[m])
    err -= err.mean()
    assert np.abs(err).max() < 0.2 and abs(r.p[cen > 0].sum() - 0.5) < 0.03


def _profile_error(rule, steps):
    well = toy.DoubleWell(v0=6.0)
    centers = np.arange(-1.6, 1.601, 0.2)
    log, _ = toy.window_exchange(well, centers, 20.0, 20000, steps, seed=3, swap_rule=rule)
    edges = np.arange(-2.0, 2.0001, 0.1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges, log.x[1000:], side="right") - 1, 0, cen.size - 1)
    counts = np.array([np.bincount(idx[:, k], minlength=cen.size) for k in range(centers.size)], float)
    r = fe.wham(counts, fe.harmonic_bias(centers, 20.0, cen))
    p_true = well.p_bins(edges)
    m = p_true > 2e-3
    err = np.log(np.maximum(r.p[m], 1e-12) / p_true[m])
    return float(np.abs(err - err.mean()).max())


def test_wrong_rule_distorts_the_profile_when_the_kernel_is_slow():
    """With a fast per-window kernel a wrong swap rule is harmless to the profile (it re-equilibrates), which is why
    the swap-rule check, not the profile, is the sensitive detector; with 2 steps per block the profile is wrong too."""
    assert _profile_error("correct", 2) < 0.25
    assert _profile_error("always", 2) > 1.0


def test_block_filter_does_not_cross_the_barrier_per_move_does():
    well = toy.DoubleWell(v0=8.0)
    pm = toy.metropolis_window(well, 0.0, 20.0, -1.0, 150, 100, seed=1, n_chains=8)
    bf, acc = toy.block_filter_window(well, 0.0, 20.0, -1.0, 150, 100, seed=1, n_chains=8)
    assert (pm > 0).mean() > 0.3                  # per-move bias pulls every chain across within a few blocks
    assert (bf > 0).mean() < 0.02                 # the filter never pushes: no crossing in the same budget
    assert 0.02 < acc < 0.5


def test_block_filter_exchange_has_label_space_trips_but_no_coordinate_trips():
    """The failure signature of the old earlier-run design: replicas travel through window labels, never through the coordinate."""
    well = toy.DoubleWell(v0=10.0)
    centers = np.arange(-1.6, 1.601, 0.4)
    log, _ = toy.window_exchange(well, centers, 12.0, 1500, 100, seed=2, kernel="block_filter", swap_rule="always")
    rl = ex.round_trips_label(log, 100)["total"]
    rt = ex.round_trips_coordinate(log, -0.9, 0.9, burn=100)
    assert rl > 200 and sum(rt["per_replica"]) <= 2 and rt["replicas_visiting_both"] <= 5
