import numpy as np

from enh_diag import markov, toy


def test_count_matrix_lag_and_sliding():
    d = np.array([0, 1, 1, 0, 1])
    C = markov.count_matrix(d, 1, 2)
    assert C.tolist() == [[0, 2], [1, 1]]
    C2 = markov.count_matrix(d, 2, 2)
    assert C2.sum() == 3 and C2.tolist() == [[0, 1], [1, 1]]
    assert markov.count_matrix(d, 2, 2, sliding=False).sum() == 2


def test_detailed_balance_passes_for_reversible_chain_and_flags_a_cycle():
    T, pi = toy.random_reversible_chain(6, 1)
    x = toy.simulate_chain(T, 60000, 3)
    r = markov.detailed_balance_residual(markov.count_matrix(x, 1, 6))
    assert not r["violated"] and r["relative_residual"] < 0.05
    # negative control: a driven cycle 0 -> 1 -> 2 -> 3 -> 0 violates detailed balance
    Tc = np.array([[0.5, 0.4, 0.0, 0.1], [0.1, 0.5, 0.4, 0.0], [0.0, 0.1, 0.5, 0.4], [0.4, 0.0, 0.1, 0.5]])
    xc = toy.simulate_chain(Tc, 60000, 3)
    rc = markov.detailed_balance_residual(markov.count_matrix(xc, 1, 4))
    assert rc["violated"] and rc["relative_residual"] > 0.3 and rc["pvalue"] < 1e-6


def test_chapman_kolmogorov_passes_for_markov_chain_and_fails_for_non_markov_lumping():
    T, _ = toy.random_reversible_chain(5, 2)
    ok = markov.chapman_kolmogorov(toy.simulate_chain(T, 60000, 5), 1, 5)
    assert ok["passed"]
    obs, hidden = toy.lumped_non_markov_chain(300000, 2)
    bad = markov.chapman_kolmogorov(obs, 1, 2)
    assert not bad["passed"] and bad["max_abs_z"] > 6
    # the same observed process is Markovian enough at a long lag: z shrinks (documented, not gated)
    longer = markov.chapman_kolmogorov(obs, 20, 2, ks=(2, 3))
    assert longer["max_abs_z"] < bad["max_abs_z"]


def test_stationary_distribution_of_known_matrix():
    T, pi = toy.birth_death_chain(4, 0.25, bias=[0.0, 0.5, 1.0, 0.2])
    assert np.allclose(markov.stationary_distribution(T), pi)
