import numpy as np
import pytest

from enh_diag import freeenergy as fe
from enh_diag import toy


@pytest.fixture(scope="module")
def umbrella_data():
    """Independent per-move windows on the double well (v0 = 6): analytic p(x) is known."""
    well = toy.DoubleWell(v0=6.0)
    centers = np.arange(-1.6, 1.601, 0.2)
    kappa = 20.0
    edges = np.arange(-2.0, 2.0001, 0.1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    counts = np.zeros((centers.size, cen.size))
    for k, c in enumerate(centers):
        x = toy.metropolis_window(well, c, kappa, c, 500, 30, seed=100 + k, n_chains=8)[50:]
        idx = np.clip(np.searchsorted(edges, x.ravel(), side="right") - 1, 0, cen.size - 1)
        counts[k] = np.bincount(idx, minlength=cen.size)
    return well, centers, kappa, edges, cen, counts


def test_wham_recovers_analytic_pmf(umbrella_data):
    well, centers, kappa, edges, cen, counts = umbrella_data
    u = fe.harmonic_bias(centers, kappa, cen)
    r = fe.wham(counts, u)
    assert r.info.converged and r.info.connected
    p_true = well.p_bins(edges)
    m = p_true > 2e-3
    err = np.log(r.p[m] / p_true[m])
    err -= err.mean()
    assert np.abs(err).max() < 0.25
    assert abs(r.p[cen > 0].sum() - 0.5) < 0.03


def test_negative_control_wrong_bias_is_detected(umbrella_data):
    well, centers, kappa, edges, cen, counts = umbrella_data
    u_wrong = fe.harmonic_bias(centers[::-1] * 0.5, kappa, cen)       # wrong window centres
    r = fe.wham(counts, u_wrong)
    p_true = well.p_bins(edges)
    m = p_true > 2e-3
    err = np.log(np.maximum(r.p[m], 1e-12) / p_true[m])
    err -= err.mean()
    assert np.abs(err).max() > 0.8


def test_mbar_matches_wham_and_is_independent_code(umbrella_data):
    well, centers, kappa, edges, cen, counts = umbrella_data
    u = fe.harmonic_bias(centers, kappa, cen)
    w = fe.wham(counts, u)
    m, occ = fe.mbar_from_histograms(counts, u)
    assert m.info.converged
    pm = np.zeros(cen.size)
    pm[occ] = m.unbiased_weights()
    assert np.abs(pm - w.p).max() < 1e-8
    assert abs(fe.delta_g(pm, cen, 0.0) - fe.delta_g(w.p, cen, 0.0)) < 1e-6


def test_mbar_sample_level_equals_collapsed(umbrella_data):
    """Sample-level MBAR (continuous coordinate, no binning of the data) agrees with histogram WHAM within the bin error."""
    well, centers, kappa, edges, cen, counts = umbrella_data
    xs, ks = [], []
    for k, c in enumerate(centers):
        x = toy.metropolis_window(well, c, kappa, c, 200, 30, seed=500 + k, n_chains=4)[20:].ravel()
        xs.append(x)
        ks.append(np.full(x.size, k))
    x = np.concatenate(xs)
    n_k = np.array([a.size for a in xs], float)
    u_kn = fe.harmonic_bias(centers, kappa, x)
    m = fe.mbar(u_kn, n_k)
    assert m.info.converged
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, cen.size - 1)
    pm = fe.mbar_pmf(m, idx, cen.size)
    c2 = np.array([np.bincount(np.clip(np.searchsorted(edges, a, side="right") - 1, 0, cen.size - 1), minlength=cen.size) for a in xs], float)
    w = fe.wham(c2, fe.harmonic_bias(centers, kappa, cen))
    mask = well.p_bins(edges) > 5e-3
    d = np.log(pm[mask] / w.p[mask])
    assert np.abs(d - d.mean()).max() < 0.15           # bin-centre bias approximation of WHAM, not a solver difference
    assert abs(pm[cen > 0].sum() - w.p[cen > 0].sum()) < 0.02


def test_pymbar_cross_check_if_installed():
    pymbar = pytest.importorskip("pymbar")
    well = toy.DoubleWell(v0=3.0)
    centers = np.arange(-1.4, 1.401, 0.35)
    kappa = 15.0
    xs = [toy.metropolis_window(well, c, kappa, c, 150, 30, seed=900 + k, n_chains=4)[20:].ravel() for k, c in enumerate(centers)]
    x = np.concatenate(xs)
    n_k = np.array([a.size for a in xs])
    u_kn = fe.harmonic_bias(centers, kappa, x)
    mine = fe.mbar(u_kn, n_k.astype(float))
    ref = pymbar.MBAR(u_kn, n_k)
    f_ref = np.asarray(ref.f_k)
    assert np.abs((mine.f - mine.f[0]) - (f_ref - f_ref[0])).max() < 1e-5


def test_overlap_matrix_rows_sum_to_one_and_flags_sparse_windows(umbrella_data):
    well, centers, kappa, edges, cen, counts = umbrella_data
    u = fe.harmonic_bias(centers, kappa, cen)
    m, occ = fe.mbar_from_histograms(counts, u)
    O = m.overlap_matrix()
    assert np.allclose(O.sum(axis=1), 1.0, atol=1e-8)
    assert min(min(O[k, k + 1], O[k + 1, k]) for k in range(len(centers) - 1)) > 0.03
    # negative control: windows 1.0 apart with the same stiffness barely overlap
    sparse = np.arange(-1.6, 1.601, 1.0)
    cs = np.zeros((sparse.size, cen.size))
    for k, c in enumerate(sparse):
        x = toy.metropolis_window(well, c, 60.0, c, 200, 30, seed=7 + k, n_chains=4)[20:].ravel()
        cs[k] = np.bincount(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, cen.size - 1), minlength=cen.size)
    m2, _ = fe.mbar_from_histograms(cs, fe.harmonic_bias(sparse, 60.0, cen))
    O2 = m2.overlap_matrix()
    assert min(min(O2[k, k + 1], O2[k + 1, k]) for k in range(sparse.size - 1)) < 0.03


def test_disconnected_windows_are_flagged():
    q = np.arange(0, 20)
    u = fe.harmonic_bias([2.0, 17.0], 50.0, q)
    c = np.zeros((2, 20))
    c[0, 1:4] = [30, 40, 30]
    c[1, 16:19] = [30, 40, 30]
    r = fe.wham(c, u)
    assert not r.info.connected


def test_wham_effective_counts_do_not_change_point_estimate(umbrella_data):
    well, centers, kappa, edges, cen, counts = umbrella_data
    u = fe.harmonic_bias(centers, kappa, cen)
    a = fe.wham(counts, u)
    b = fe.wham(counts, u, n_eff=counts.sum(axis=1) / 10.0)
    assert np.abs(a.p - b.p).max() < 5e-3


def test_delta_g_and_threshold_scan():
    q = np.arange(10)
    p = np.zeros(10)
    p[[2, 8]] = [0.2, 0.8]
    assert fe.delta_g(p, q, 5) == pytest.approx(-np.log(4.0))
    sc = fe.delta_g_scan(p, q, 5, offsets=(-2, 0, 2))
    assert sc["robust"] and sc["range"] == pytest.approx(0.0)
    # R1-like case: all mass inside the 'folded' basin, threshold inside the basin -> strongly threshold dependent
    p2 = np.zeros(10)
    p2[3:8] = [0.01, 0.04, 0.2, 0.5, 0.25]
    sc2 = fe.delta_g_scan(p2, q, 5, offsets=(-2, 0, 2))
    assert not sc2["robust"] and sc2["range"] > 2
    p3 = np.zeros(10)
    p3[:3] = 1.0
    assert fe.delta_g(p3, q, 5) is None
    assert not fe.delta_g_scan(p3, q, 5)["robust"]


def test_bayesian_bootstrap_interval_covers_truth_and_shrinks_with_data():
    well = toy.DoubleWell(v0=3.0)
    centers = np.arange(-1.4, 1.401, 0.35)
    kappa = 15.0
    edges = np.arange(-2.0, 2.0001, 0.1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    u = fe.harmonic_bias(centers, kappa, cen)

    def widths(n_blocks, seed):
        bh = []
        for k, c in enumerate(centers):
            x = toy.metropolis_window(well, c, kappa, c, n_blocks, 30, seed=seed + k, n_chains=1)[20:, 0]
            idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, cen.size - 1)
            H, b, lim = fe.block_histograms(idx, cen.size)
            bh.append(H)
        return fe.bayesian_bootstrap_dg(bh, u, cen, [0.0], n_boot=150, seed=1)[0.0]
    w1 = widths(400, 1000)
    w4 = widths(1600, 2000)
    assert w1["lo"] <= 0.0 <= w1["hi"] or w4["lo"] <= 0.0 <= w4["hi"]
    assert w4["width"] < 0.8 * w1["width"]


def test_profile_max_difference():
    p1 = np.array([0.1, 0.2, 0.3, 0.4])
    p2 = np.array([0.1, 0.2, 0.3, 0.4 * np.exp(3.0)])
    mask = np.array([True, True, True, False])
    assert fe.profile_max_difference(p1, p2, mask) == pytest.approx(0.0, abs=1e-12)
    assert fe.profile_max_difference(p1, p2, np.array([True, True, True, True])) > 0.5
    assert np.isinf(fe.profile_max_difference(p1, np.array([0.0, 0.2, 0.3, 0.5]), np.ones(4, bool)))
