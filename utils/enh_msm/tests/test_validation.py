"""Chapman-Kolmogorov test and stuck-data flags, each with a negative control."""
import numpy as np
import pytest

import enh_msm as E
from synth import hidden_cycle_observed, metastable_t, reversibilise, sample_chain


def chain():
    return reversibilise(metastable_t())


@pytest.mark.parametrize("seed", range(8))
def test_ck_passes_for_markov_chain(seed):
    d = sample_chain(chain(), 200, 250, np.random.default_rng(100 + seed))
    m = E.MSM.estimate(d, 2)
    sets = E.metastable_sets(m, 2)
    assert sorted(len(s) for s in sets) in ([2, 3],)
    ck = E.chapman_kolmogorov(d, 2, sets, k_max=4, n_boot=60, seed=seed)
    assert ck["passed"], (ck["diff"], ck["sd"])
    assert ck["n_boot_valid"] >= 55


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("lag", [1, 2])
def test_ck_fails_for_non_markovian_chain_at_short_lag(seed, lag):
    """Hidden 4-cycle observed as two states: the observed process is not Markov at lag <= 2."""
    d = hidden_cycle_observed(200, 250, np.random.default_rng(seed))
    ck = E.chapman_kolmogorov(d, lag, [[0], [1]], k_max=4, n_boot=60, seed=seed)
    assert not ck["passed"]
    assert np.abs(ck["diff"]).max() > 0.05  # failure is large, not marginal


def test_ck_passes_for_non_markovian_chain_at_long_lag():
    d = hidden_cycle_observed(400, 400, np.random.default_rng(1))
    ck = E.chapman_kolmogorov(d, 10, [[0], [1]], k_max=3, n_boot=60, seed=1)
    assert ck["passed"], (ck["diff"], ck["sd"])


def test_ck_wrong_rule_is_detected():
    """Mutating the test (predicting with T(tau)^(k+1) instead of T(tau)^k) must fail on Markov data."""
    d = sample_chain(chain(), 200, 250, np.random.default_rng(5))
    m = E.MSM.estimate(d, 2)
    sets = E.metastable_sets(m, 2)
    ck = E.chapman_kolmogorov(d, 2, sets, k_max=4, n_boot=40)
    assert ck["passed"]
    from enh_msm import validation as V
    n = E.counts.n_states_of(d)
    counts = [E.count_matrix(d, 2 * k, n) for k in range(1, 6)]
    act, pred, est = V._ck_curves(counts[:4], [2, 4, 6, 8], 1.0, sets)
    # shifted prediction pred(k+1) vs est(k): the discrepancy is far above the noise level
    act, pred5, _ = V._ck_curves(counts, [2, 4, 6, 8, 10], 1.0, sets)
    assert np.abs(pred5[:, 1:] - est[:, :4]).max() > 5 * ck["sd"][:, 1:].max()


def test_stuck_report_flags_disconnected_basins():
    t = np.zeros((6, 6))
    t[:3, :3] = [[0.9, 0.1, 0], [0.1, 0.8, 0.1], [0, 0.1, 0.9]]
    t[3:, 3:] = [[0.9, 0.1, 0], [0.1, 0.8, 0.1], [0, 0.1, 0.9]]
    rng = np.random.default_rng(0)
    d = sample_chain(t, 100, 200, rng, start=np.repeat([0, 3], 50))
    rep = E.stuck_report(d, 2, sets=[[0, 1, 2], [3, 4, 5]])
    assert not rep.ok
    assert "disconnected" in rep.codes() and "few_crossings" in rep.codes()
    rep2 = E.stuck_report(d, 2)  # no sets given: still flagged through the components
    assert not rep2.ok and "disconnected" in rep2.codes()


def test_stuck_report_flags_rare_crossings_and_frozen_runs():
    t = chain().copy()
    # make the barrier state nearly impassable: cut the bridge through state 2 to 1e-4
    t[2] = [0.0, 0.0, 0.9999, 0.00005, 0.00005]
    t[:, 2] = t[:, 2] * 1e-4
    t = t / t.sum(axis=1, keepdims=True)
    d = sample_chain(t, 60, 150, np.random.default_rng(2), start=np.repeat([0, 4], 30))
    rep = E.stuck_report(d, 1, sets=[[0, 1, 2], [3, 4]])
    assert not rep.ok and "few_crossings" in rep.codes()
    frozen = [np.zeros(100, dtype=int) for _ in range(10)] + [np.ones(100, dtype=int)]
    assert "frozen_trajectories" in E.stuck_report(frozen, 1).codes()


def test_stuck_report_passes_well_mixed_data():
    d = sample_chain(chain(), 200, 250, np.random.default_rng(7))
    rep = E.stuck_report(d, 2)
    assert rep.ok, str(rep)
    assert rep.stats["trajectory_mixing_fraction"] > 0.1
    # slow timescale (~40 frames) vs trajectory length 250: resolved, no warning
    assert "its_unresolved" not in rep.codes()
    short = sample_chain(chain(), 400, 20, np.random.default_rng(7))
    assert "its_unresolved" in E.stuck_report(short, 2).codes()


def test_stuck_report_counts_transitions_through_intermediate_states():
    # states 0 (set A), 1 (in neither set), 2 (set B): A never jumps to B directly
    through = [np.tile(np.repeat([0, 1, 2, 1], 5), 12)]
    rep = E.stuck_report(through, 1, sets=[[0], [2]])
    assert rep.stats["set_transitions"][0][1] == 12 and rep.stats["set_transitions"][1][0] == 11
    assert "few_crossings" not in rep.codes()
    # negative control: excursions into the intermediate that return to the same set are not transitions
    back = [np.tile(np.repeat([0, 1], 5), 12), np.tile(np.repeat([2, 1], 5), 12)]
    rep = E.stuck_report(back, 1, sets=[[0], [2]])
    assert rep.stats["set_transitions"][0][1] == 0 and rep.stats["set_transitions"][1][0] == 0
    assert "few_crossings" in rep.codes()
