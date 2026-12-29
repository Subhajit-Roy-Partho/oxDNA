"""Discretisation, counts, reversible MLE, implied timescales, TPT on synthetic chains with known T."""
import numpy as np
import pytest

import enh_msm as E
from synth import metastable_t, reversibilise, sample_chain, stationary


def true_chain():
    t = reversibilise(metastable_t())
    return t, stationary(t)


def test_kmeans_recovers_blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0], [5, 5], [-5, 5]])
    x = np.concatenate([c + 0.3 * rng.normal(size=(300, 2)) for c in centres])
    d = E.KMeansDiscretizer(3, scale="none", seed=1).fit(x)
    found = d.centers_[np.argsort(d.centers_[:, 0])]
    assert np.allclose(found, centres[np.argsort(centres[:, 0])], atol=0.1)
    lab = d.assign(x)
    assert len(np.unique(lab)) == 3
    assert all(len(np.unique(lab[i * 300:(i + 1) * 300])) == 1 for i in range(3))


def test_kmeans_fewer_unique_points_than_k():
    d = E.KMeansDiscretizer(10, scale="none").fit(np.array([[0.0], [1.0], [0.0], [1.0]]))
    assert d.n_states == 2 and d.n_clusters == 10


def test_count_matrix_sliding_and_strided():
    d = [np.array([0, 1, 1, 2, 0]), np.array([2, 2, 0])]
    c1 = E.count_matrix(d, 1, 3)
    assert c1.sum() == 4 + 2
    expect = np.zeros((3, 3))
    for a, b in [(0, 1), (1, 1), (1, 2), (2, 0), (2, 2), (2, 0)]:
        expect[a, b] += 1
    assert np.array_equal(c1, expect)
    c2 = E.count_matrix(d, 2, 3)  # pairs (0,1),(1,2),(2,0) from traj 0 ; (2,0) from traj 1
    assert c2.sum() == 3 + 1
    c2n = E.count_matrix(d, 2, 3, sliding=False)  # t = 0, 2 only
    assert c2n.sum() == 2 + 1
    # no counts across trajectory boundaries and negative labels are skipped
    assert E.count_matrix([np.array([0, -1, 1])], 1, 2).sum() == 0


def test_connected_sets():
    c = np.array([[5, 1, 0, 0], [1, 5, 0, 0], [0, 0, 4, 1], [0, 0, 1, 4.0]])
    sets = E.strongly_connected_sets(c)
    assert len(sets) == 2
    c[1, 2] = 1  # one-way bridge: still two strong components
    assert len(E.strongly_connected_sets(c)) == 2
    c[2, 1] = 1
    assert len(E.strongly_connected_sets(c)) == 1


def test_mle_exact_on_expected_counts():
    """Counts equal to the exact expectation pi_i T_ij * N must give back T and pi."""
    t, pi = true_chain()
    c = 1e6 * pi[:, None] * t
    that, phat = E.estimate_reversible(c)
    assert np.abs(that - t).max() < 1e-8
    assert np.abs(phat - pi).max() < 1e-8


def test_mle_is_reversible_and_stochastic_on_nonreversible_counts():
    rng = np.random.default_rng(3)
    c = rng.integers(1, 30, size=(6, 6)).astype(float)  # arbitrary, strongly non-symmetric
    t, pi = E.estimate_reversible(c)
    assert np.allclose(t.sum(axis=1), 1)
    assert np.abs(pi[:, None] * t - (pi[:, None] * t).T).max() < 1e-9
    assert np.abs(pi @ t - pi).max() < 1e-9


def test_recovers_stationary_distribution_and_eigenvalues():
    t, pi = true_chain()
    rng = np.random.default_rng(11)
    d = sample_chain(t, 300, 300, rng)
    m = E.MSM.estimate(d, 1)
    w_true = np.sort(np.linalg.eigvals(t).real)[::-1]
    assert np.abs(m.pi - pi).max() < 0.012
    assert np.abs(m.eigenvalues(5) - w_true).max() < 0.02
    assert m.active_fraction() == 1.0


def test_negative_control_nonreversible_estimator_biases_pi_less_than_reversible_when_starts_biased():
    """All trajectories start in state 0: the pi of the non-reversible estimator is the stationary
    vector of the observed T, the reversible one uses detailed balance.  Both must still be close
    for long trajectories, so this checks that the two estimators agree on equilibrium data
    (guards against a wrong normalisation in either)."""
    t, pi = true_chain()
    d = sample_chain(t, 100, 1000, np.random.default_rng(5), start=0)
    mr = E.MSM.estimate(d, 1, reversible=True)
    mn = E.MSM.estimate(d, 1, reversible=False)
    assert np.abs(mr.pi - mn.pi).max() < 0.01
    assert np.abs(mr.pi - pi).max() < 0.01


def test_timescales_flat_in_lag_for_markov_chain():
    t, _ = true_chain()
    d = sample_chain(t, 400, 300, np.random.default_rng(2))
    res = E.implied_timescales(d, [1, 2, 4, 8, 12], k=2, n_boot=30, seed=1)
    w = np.sort(np.linalg.eigvals(t).real)[::-1]
    its_true = -1.0 / np.log(w[1:3])
    # every lag within 3 bootstrap se (+3 %) of the analytic value
    for i in range(2):
        assert np.all(np.abs(res["its"][:, i] - its_true[i]) <= 3 * res["se"][:, i] + 0.03 * its_true[i])
    assert E.its_flatness(res, 0)["flat"]
    assert np.all(res["n_valid"] == 30)


def test_its_not_flat_for_hidden_cycle_at_short_lag():
    """Negative control for flatness: a lag that is shorter than the hidden dynamics gives an ITS
    that changes with lag by far more than its error."""
    from synth import hidden_cycle_observed
    d = hidden_cycle_observed(300, 400, np.random.default_rng(4), p_stay=0.8)
    res = E.implied_timescales(d, [1, 2, 4], k=1, n_boot=20, seed=1)
    assert np.all(np.isfinite(res["its"][:, 0])) and res["its"][0, 0] > 1.3 * res["its"][2, 0]
    assert not E.its_flatness(res, 0, rtol=0.1)["flat"]


def test_tpt_two_state_analytic():
    p, q = 0.02, 0.05
    t = np.array([[1 - p, p], [q, 1 - q]])
    pi = np.array([q, p]) / (p + q)
    r = E.tpt_rates(t, pi, [0], [1], lag_time=2.0)
    assert r["k_ab"] == pytest.approx(p / 2.0)
    assert r["mfpt_tpt"] == pytest.approx(2.0 / p)
    assert r["mfpt_hit"] == pytest.approx(2.0 / p)


def test_committor_birth_death_is_linear_for_symmetric_walk():
    n = 9
    t = np.zeros((n, n))
    for i in range(n):
        t[i, max(i - 1, 0)] += 0.5
        t[i, min(i + 1, n - 1)] += 0.5
    pi = np.ones(n) / n
    qp, qm = E.committors(t, [0], [n - 1], pi)
    assert np.allclose(qp, np.arange(n) / (n - 1))
    assert np.allclose(qm, 1 - qp)


def test_mfpt_matches_simulation_and_gambler_ruin():
    n = 6
    t = np.zeros((n, n))
    t[0, 1] = 1.0  # reflecting wall
    for i in range(1, n):
        t[i, i - 1] += 0.5
        t[i, min(i + 1, n - 1)] += 0.5
    m = E.mfpt_to_set(t, [n - 1])
    # reflecting at 0, absorbing at n-1: m_i = (n-1)^2 - i^2
    assert np.allclose(m, [(n - 1) ** 2 - i * i for i in range(n)])
    rng = np.random.default_rng(0)
    times = []
    for _ in range(3000):
        x, k = 0, 0
        while x < n - 1:
            x = 1 if x == 0 else x + (1 if rng.random() < 0.5 else -1)
            k += 1
        times.append(k)
    assert np.mean(times) == pytest.approx(m[0], rel=0.05)


def test_estimated_mfpt_on_metastable_chain_within_bootstrap_error():
    t, pi = true_chain()
    a, b = [0, 1], [3, 4]
    truth = E.tpt_rates(t, pi, a, b)["mfpt_hit"]
    d = sample_chain(t, 300, 400, np.random.default_rng(9))
    vals = []
    for s in E.bootstrap_trajectories(d, 30, 1):
        m = E.MSM.estimate(s, 1, n_states=5)
        idx = {s_: i for i, s_ in enumerate(m.active_set)}
        vals.append(E.tpt_rates(m.transition_matrix, m.pi, [idx[i] for i in a], [idx[i] for i in b])["mfpt_hit"])
    m0 = E.MSM.estimate(d, 1)
    est = E.tpt_rates(m0.transition_matrix, m0.pi, a, b)["mfpt_hit"]
    assert abs(est - truth) < 3 * np.std(vals)


def test_oxdna_io_roundtrip_and_kabsch(tmp_path):
    top = tmp_path / "t.top"
    top.write_text("4 1\n1 A -1 1\n1 C 0 2\n1 G 1 3\n1 T 2 -1\n")
    t = E.oxdna_io.read_topology(top)
    assert t.n == 4 and t.bases == list("ACGT") and t.n3[0] == -1 and t.n5[0] == 1
    top2 = tmp_path / "t2.top"
    top2.write_text("4 1 5->3\nACGT\n")
    t2 = E.oxdna_io.read_topology(top2)
    assert t2.n3[0] == 1 and t2.n5[0] == -1 and t2.new_style
    bad = tmp_path / "bad.top"
    bad.write_text("4 1\n1 A -1 1\n")
    with pytest.raises(ValueError, match="bad.top"):
        E.oxdna_io.read_topology(bad)
    rng = np.random.default_rng(0)
    f = E.oxdna_io.Frame(5.0, np.array([20.0, 20, 20]), rng.normal(size=(4, 3)), rng.normal(size=(4, 3)),
                         rng.normal(size=(4, 3)))
    p = tmp_path / "c.conf"
    E.oxdna_io.write_conf(p, f)
    g = E.oxdna_io.read_frame(p, 4, 0)
    assert np.allclose(g.pos, f.pos) and np.allclose(g.a1, f.a1) and g.t == 5.0
    # trajectory of two frames
    p2 = tmp_path / "traj.dat"
    p2.write_text(p.read_text() + p.read_text())
    assert E.oxdna_io.count_frames(p2, 4) == 2
    assert [i for i, _ in E.oxdna_io.iter_frames(p2, 4)] == [0, 1]
    # Kabsch: rotated + shifted copy has zero RMSD, a perturbed one does not
    x = rng.normal(size=(10, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    assert E.oxdna_io.kabsch_rmsd(x @ q.T + 3.0, x) < 1e-6  # sqrt of a rounding-level msd
    y = x.copy()
    y[0] += 1.0
    assert E.oxdna_io.kabsch_rmsd(y, x) > 0.1
    # a mirror image must NOT be matched by a proper rotation
    assert E.oxdna_io.kabsch_rmsd(x * np.array([1, 1, -1]), x) > 0.1
    trunc = tmp_path / "trunc.dat"
    trunc.write_text(p.read_text()[:-40])
    with pytest.raises(ValueError, match="truncated|non-numeric|columns"):
        list(E.oxdna_io.iter_frames(trunc, 4))
