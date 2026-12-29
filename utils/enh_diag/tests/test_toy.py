import numpy as np
import pytest

from enh_diag import markov, toy
from enh_diag import timeseries as ts


def test_exact_density_is_normalised_symmetric_and_bimodal():
    w = toy.DoubleWell(v0=6.0)
    edges = np.arange(-2.5, 2.5001, 0.1)
    p = w.p_bins(edges)
    assert p.sum() == pytest.approx(1.0, abs=1e-4)
    assert np.allclose(p, p[::-1], atol=1e-8)
    cen = 0.5 * (edges[:-1] + edges[1:])
    assert p[np.argmin(np.abs(cen))] < 1e-2 * p.max()


def test_metropolis_equilibrium_matches_exact_density():
    w = toy.DoubleWell(v0=2.0)
    x = toy.metropolis_window(w, 0.0, 0.0, -1.0, 4000, 20, seed=5, n_chains=8)[200:].ravel()
    edges = np.arange(-2.5, 2.5001, 0.25)
    h = np.histogram(x, edges)[0] / x.size
    p = w.p_bins(edges)
    m = p > 0.01
    assert np.abs(h[m] - p[m]).max() < 0.02


def test_exact_mfpt_matches_direct_langevin_and_kramers_is_close():
    w2 = toy.DoubleWell(v0=2.0)
    tr = toy.langevin(w2, np.full(300, -1.0), 60000, 1e-3, seed=1, record_every=10)
    hit = tr >= 0.9
    first = np.where(hit.any(0), hit.argmax(0), -1)
    assert (first >= 0).all()
    t_sim = (first * 10 * 1e-3).mean()
    t_exact = w2.mfpt(-1.0, 0.9)
    assert abs(t_sim - t_exact) / t_exact < 0.2
    w = toy.DoubleWell(v0=8.0)
    assert abs(w.kramers_rate() * w.mfpt(-1.0, 0.9) - 1.0) < 0.15


def test_ffs_reproduces_exact_rate_and_interface_probabilities():
    w = toy.DoubleWell(v0=5.0)
    lam_a = -0.9
    ifs = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9]
    exact = w.ffs_exact(lam_a, ifs, 0.9)
    r = toy.ffs(w, lam_a, ifs, 0.9, seed=5)
    assert 0.7 < r["rate"] / exact["rate"] < 1.4
    assert len(r["flux_groups"]) >= 2
    f = np.array(r["flux_groups"])
    assert f.std() / f.mean() < 0.05                        # independent flux estimates agree
    # the exact FFS-type rate equals the exact inverse mean first-passage time (large barrier, A-state boundary near the well)
    assert abs(exact["rate"] * w.mfpt(-1.0, 0.9) - 1.0) < 0.05
    p = np.array(r["interface_probs"])
    e = np.array(r["interface_prob_err"])
    assert np.all(np.abs(p - np.array(exact["interface_probs"])) < 4 * e + 0.02)


def test_ffs_negative_controls():
    w = toy.DoubleWell(v0=5.0)
    with pytest.raises(ValueError):
        toy.ffs(w, -0.5, [-0.8, 0.0, 0.9], 0.9, seed=1)            # A boundary above the first interface
    with pytest.raises(ValueError):
        toy.ffs(w, -0.9, [-0.8, 0.0, 0.8], 0.9, seed=1)            # last interface is not B
    exact = w.ffs_exact(-0.9, [-0.8, 0.0, 0.9], 0.9)
    r = toy.ffs(w, -0.9, [-0.8, 0.0, 0.9], 0.9, seed=2, n_trials=3000)
    wrong = r["flux"] * float(np.prod(r["interface_probs"][:-1]))   # dropping the last interface overestimates the rate
    assert wrong > 1.5 * exact["rate"]


def test_birth_death_chain_has_known_stationary_distribution_and_simulation_agrees():
    T, pi = toy.birth_death_chain(5, 0.3, bias=[0, 0.5, 1, 0.5, 0])
    assert np.allclose(T.sum(axis=1), 1.0) and np.allclose(pi @ T, pi)
    assert np.allclose(pi[:, None] * T, (pi[:, None] * T).T)           # detailed balance by construction
    x = toy.simulate_chain(T, 200000, 1)
    freq = np.bincount(x, minlength=5) / x.size
    assert np.abs(freq - pi).max() < 0.02
    Th = markov.row_stochastic(markov.count_matrix(x, 1, 5))
    assert np.abs(Th - T).max() < 0.02


def test_seeds_are_deterministic():
    w = toy.DoubleWell()
    a = toy.metropolis_window(w, 0.0, 5.0, -1.0, 20, 10, seed=3)
    b = toy.metropolis_window(w, 0.0, 5.0, -1.0, 20, 10, seed=3)
    c = toy.metropolis_window(w, 0.0, 5.0, -1.0, 20, 10, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    T, _ = toy.random_reversible_chain(4, 1)
    assert np.array_equal(toy.simulate_chain(T, 100, 9), toy.simulate_chain(T, 100, 9))


def test_unbiased_double_well_chain_is_slow_so_ess_is_small():
    """Sanity of the diagnostics on the toy itself: a Metropolis chain in the barrier-6 well has a long tau for x."""
    w = toy.DoubleWell(v0=6.0)
    x = toy.metropolis_window(w, 0.0, 0.0, -1.0, 6000, 10, seed=1, n_chains=1)[:, 0]
    assert ts.tau_int(x).ess < 0.2 * x.size
