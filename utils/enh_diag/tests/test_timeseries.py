import numpy as np
import pytest

from conftest import ar1, tau_ar1
from enh_diag import timeseries as ts


def test_tau_int_recovers_ar1():
    phi = 0.9
    est = [ts.tau_int(ar1(100000, phi, s)).tau for s in range(8)]
    assert abs(np.mean(est) - tau_ar1(phi)) / tau_ar1(phi) < 0.06


def test_ess_of_ar1_known_tau():
    phi, n = 0.8, 60000
    e = ts.ess(ar1(n, phi, 3))
    assert 0.8 * n / tau_ar1(phi) < e < 1.2 * n / tau_ar1(phi)


def test_white_noise_tau_one():
    t = ts.tau_int(np.random.default_rng(0).standard_normal(20000))
    assert 0.8 < t.tau < 1.3 and t.reliable


def test_constant_series_has_ess_one():
    t = ts.tau_int(np.full(1000, 3.0))
    assert t.constant and t.ess == 1.0 and not t.reliable
    assert ts.sem_ess(np.full(1000, 3.0)) == 0.0


def test_random_walk_flagged_unreliable():
    rw = np.cumsum(np.random.default_rng(1).standard_normal(5000))
    t = ts.tau_int(rw)
    assert not t.reliable          # N < 50 tau (the Sokal window may or may not be found)
    assert t.ess < 25          # a random walk has a handful of independent samples


def test_short_series_flagged_unreliable():
    assert not ts.tau_int(ar1(300, 0.95, 2)).reliable


def test_negative_control_naive_sem_underestimates():
    x = ar1(40000, 0.95, 5)
    naive = x.std(ddof=1) / np.sqrt(x.size)
    assert ts.sem_ess(x) > 4 * naive           # ESS-based SEM is much larger than the iid SEM for tau = 39


def test_block_average_plateau_on_ar1():
    phi, n = 0.9, 2 ** 17
    x = ar1(n, phi, 11)
    b = ts.block_average(x)
    theory = np.sqrt(x.var() * tau_ar1(phi) / n)
    assert b.plateau
    assert abs(b.sem_plateau - theory) / theory < 0.3
    assert b.sem_plateau > 3 * b.naive_sem


def test_block_average_no_plateau_for_random_walk_and_stuck_series():
    rw = np.cumsum(np.random.default_rng(2).standard_normal(2 ** 16))
    assert not ts.block_average(rw).plateau
    stuck = np.concatenate([np.zeros(2 ** 15), np.ones(2 ** 15)]) + 0.01 * np.random.default_rng(3).standard_normal(2 ** 16)
    assert not ts.block_average(stuck).plateau
    assert not ts.block_average(np.full(4096, 2.0)).plateau


def test_block_average_needs_enough_blocks():
    assert not ts.block_average(ar1(60, 0.5, 1)).plateau


def test_chodera_finds_planted_burn_in():
    n = 20000
    x = ar1(n, 0.9, 4)
    transient = 12.0 * np.exp(-np.arange(n) / 400.0)
    y = x + transient
    r = ts.detect_equilibration(y)
    assert 300 <= r.t0 <= 4000
    assert not r.at_limit
    assert abs(y[r.t0:].mean()) < abs(y.mean())          # burn-in removal reduces the bias
    assert ts.detect_equilibration(x).t0 < r.t0          # the stationary series asks for less burn-in


def test_chodera_at_limit_for_a_slowly_relaxing_series():
    n = 8000
    x = np.random.default_rng(1).standard_normal(n) + 10 * np.exp(-np.arange(n) / 3000.0)
    assert ts.detect_equilibration(x).at_limit          # equilibration not detected within the run


def test_chodera_cannot_see_a_pure_drift_but_the_drift_test_does():
    n = 8000
    x = np.cumsum(np.random.default_rng(7).standard_normal(n)) * 0.05 + np.linspace(0, 50, n)
    t0 = ts.detect_equilibration(x).t0
    assert ts.drift_test(x[t0:])["drift_z"] > 3


def test_split_rhat_identical_chains_ok_and_stuck_chains_flagged():
    good = [ar1(4000, 0.5, s) for s in range(4)]
    assert ts.split_rhat(good)["rhat"] < 1.05
    stuck = [np.full(4000, -1.0) + 0.01 * ar1(4000, 0.5, 1), np.full(4000, 1.0) + 0.01 * ar1(4000, 0.5, 2)]
    r = ts.split_rhat(stuck)
    assert r["rhat"] > 1.5 and r["rhat_classic"] > 10      # rank normalisation bounds the bulk value; classic is huge
    exact = [np.full(100, 0.0), np.full(100, 1.0)]
    assert ts.split_rhat(exact)["rhat_classic"] == float("inf")


def test_split_rhat_catches_trend_in_single_chain():
    x = ar1(4000, 0.5, 9) + np.linspace(0, 6, 4000)
    assert ts.split_rhat([x, ar1(4000, 0.5, 10) + np.linspace(0, 6, 4000)])["rhat"] > 1.1


def test_two_sided_same_distribution_agrees():
    a = [ar1(8000, 0.8, 100 + i) for i in range(2)]
    b = [ar1(8000, 0.8, 200 + i) for i in range(2)]
    t = ts.two_sided_test(a, b)
    assert t["agree"] and t["rhat"] < 1.1 and t["jsd"] < 0.05


def test_two_sided_flags_stuck_chains_in_different_basins():
    rng = np.random.default_rng(0)
    left = [-1.0 + 0.1 * ar1(5000, 0.9, i) for i in range(2)]
    right = [1.0 + 0.1 * ar1(5000, 0.9, 10 + i) for i in range(2)]
    t = ts.two_sided_test(left, right)
    assert not t["agree"] and t["z"] > 2 and t["ks"] > 0.2 and not t["rhat_ok"]
    # both stuck at the same exact value: no spread, z = 0 -> agree numerically, but the ESS gate must catch it
    c = [np.full(5000, 3.0), np.full(5000, 3.0)]
    assert ts.two_sided_test(c, c)["z"] == 0.0 and ts.tau_int(c[0]).ess == 1.0


def test_two_sided_flags_same_mean_different_shape_by_ks():
    rng = np.random.default_rng(1)
    a = [rng.standard_normal(6000)]
    b = [np.where(rng.random(6000) < 0.5, -1.5, 1.5) + 0.1 * rng.standard_normal(6000)]
    t = ts.two_sided_test(a, b)
    assert t["z"] < 3 and t["ks"] > 0.2 and not t["agree"]


def test_drift_test_detects_drift_and_accepts_stationary():
    x = ar1(20000, 0.8, 3)
    assert ts.drift_test(x + np.linspace(0, 3, x.size))["drift_z"] > 3
    assert ts.drift_test(np.where(np.arange(20000) < 10000, 0.0, 1.0) + 0.1 * ar1(20000, 0.5, 4))["drift_z"] > 10


def test_ks_and_jsd_basics():
    a = np.arange(100.0)
    assert ts.ks_distance(a, a) == 0.0 and ts.ks_distance(a, a + 1000) == 1.0
    assert ts.jsd(a, a) == pytest.approx(0.0, abs=1e-12)
    assert ts.jsd(a, a + 1000) == pytest.approx(1.0, abs=1e-9)
