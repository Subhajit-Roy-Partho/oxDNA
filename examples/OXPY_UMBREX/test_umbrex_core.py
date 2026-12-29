"""
Tests of the window-exchange machinery against analytic answers (no oxpy, no MPI): run with `pytest -q test_umbrex_core.py`.

Toy: one scalar s with the free-energy profile F(s) = 3 (s^2 - 1)^2 (kT = 1), 9 harmonic windows c = -2..2 (spacing 0.5,
k = 8, z = spacing * sqrt(beta k) = 1.41). Every negative control uses the deliberately wrong sign-flipped rule.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umbrex_core import (Windows, accept_probability, exchange_step, ExchangeStats, window_pairs, run_toy_group, read_series,
                         symmetric_mutual_trap_text, check_symmetric_traps, parse_force_blocks)
from umbrex_analysis import (mbar_pmf, wham_pmf, integrated_autocorr_time, binding_free_energy, V0_SU3, reduced_bias, mbar_solve)

BETA = 1.0
F = lambda s: 3.0 * (np.asarray(s) ** 2 - 1.0) ** 2
WIN = Windows(np.linspace(-2.0, 2.0, 9), 8.0, BETA)
NB = 3000
EDGES = np.linspace(-2.5, 2.5, 26)


# --------------------------------------------------------------------------------------------------------------
# the rule
# --------------------------------------------------------------------------------------------------------------
def test_delta_and_acceptance_symmetric_under_swap():
    rng = np.random.default_rng(0)
    W = Windows([0.0, 1.0, 2.5], [2.0, 3.5, 1.2], 0.7)
    for _ in range(200):
        wa, wb = rng.choice(3, 2, replace=False)
        sa, sb = rng.normal(0, 2, 2)
        d1 = W.delta(wa, wb, sa, sb)
        d2 = W.delta(wb, wa, sb, sa)  # the same swap seen from the other replica
        assert d1 == pytest.approx(d2, abs=1e-12)
        assert accept_probability(d1) == pytest.approx(accept_probability(d2))
        # reversing the swap (the swapped state seen as the start) gives -Delta: acc(x->y)/acc(y->x) = exp(-Delta)
        assert accept_probability(d1) / accept_probability(-d1) == pytest.approx(np.exp(-d1))
    # identical windows: always accepted, Delta = 0
    W2 = Windows([1.0, 1.0], 2.0, 1.0)
    assert W2.delta(0, 1, 0.3, 2.0) == 0.0
    # the bias of the swap is zero when both replicas sit at the same CV
    assert WIN.delta(2, 3, 0.7, 0.7) == pytest.approx(0.0)


def test_exchange_step_label_invariance_and_permutation():
    rng = np.random.default_rng(1)
    cv = rng.normal(0, 1.5, 9)
    assign = np.arange(9)
    a1, sw1 = exchange_step(WIN, assign, cv, block=4, seed=7)
    perm = rng.permutation(9)  # relabel replicas: replica perm[r] plays the role of r
    cv2, assign2 = np.empty(9), np.empty(9, dtype=int)
    cv2[perm], assign2[perm] = cv, assign
    a2, sw2 = exchange_step(WIN, assign2, cv2, block=4, seed=7)
    assert np.array_equal(a2[perm], a1)  # same decisions whatever the replica labels
    assert sorted(a1.tolist()) == list(range(9))
    # deterministic: all ranks get the same answer
    a3, _ = exchange_step(WIN, assign, cv, block=4, seed=7)
    assert np.array_equal(a1, a3)
    with pytest.raises(ValueError):
        exchange_step(WIN, [0, 0, 1, 2, 3, 4, 5, 6, 7], cv, 1, 1)
    assert window_pairs(9, 2) == [(0, 1), (2, 3), (4, 5), (6, 7)] and window_pairs(9, 3) == [(1, 2), (3, 4), (5, 6), (7, 8)]


def _joint_state_counts(rule, n=200000):
    """Draw joint states of two replicas in two windows exactly from the stationary law, apply one exchange stage, count x->y."""
    W = Windows([0.0, 1.0], [2.0, 3.0], 1.0)
    svals = np.array([0.0, 1.0, 2.0])
    states, logp = [], []
    for perm in (0, 1):  # perm 0: replica0 in window0
        for s0 in svals:
            for s1 in svals:
                w = (0, 1) if perm == 0 else (1, 0)
                states.append((s0, s1, perm))
                logp.append(-(W.energy(w[0], s0) + W.energy(w[1], s1)))
    p = np.exp(logp)
    p /= p.sum()
    rng = np.random.default_rng(5)
    idx = rng.choice(len(states), n, p=p)
    N = np.zeros((len(states), len(states)))
    lookup = {st: i for i, st in enumerate(states)}
    for t, i in enumerate(idx):
        s0, s1, perm = states[i]
        assign = np.array([0, 1]) if perm == 0 else np.array([1, 0])
        new, _ = exchange_step(W, assign, np.array([s0, s1]), block=2, seed=t, rule=rule)
        j = lookup[(s0, s1, 0 if new[0] == 0 else 1)]
        N[i, j] += 1
    return N, p


def _db_z(N):
    zs = []
    for i in range(N.shape[0]):
        for j in range(i + 1, N.shape[0]):
            t = N[i, j] + N[j, i]
            if t >= 25:
                zs.append((N[i, j] - N[j, i]) / np.sqrt(t))
    return np.array(zs)


def test_detailed_balance_counts_of_the_swap_kernel():
    N, p = _joint_state_counts("metropolis")
    z = _db_z(N)
    assert z.size >= 8
    assert np.abs(z).max() < 4.0  # counted transitions x->y and y->x agree within Poisson errors
    # stationarity: the output distribution equals the input distribution
    out, inn = N.sum(axis=0), N.sum(axis=1)
    chi2 = np.sum((out - inn) ** 2 / np.maximum(inn + out, 1.0))
    assert chi2 < 40.0


def test_negative_control_signflip_breaks_detailed_balance():
    N, p = _joint_state_counts("signflip")
    z = _db_z(N)
    assert np.abs(z).max() > 8.0


def test_swap_identity_zero_free_energy_difference():
    """<exp(-Delta)> = 1 for attempted pairs of independent equilibrium replicas (exact windows sampled analytically)."""
    rng = np.random.default_rng(3)
    W = Windows([0.0, 0.6], [4.0, 4.0], 1.0)
    # replicas drawn exactly from F + window with F = 0 (Gaussian windows)
    sa = rng.normal(0.0, 1 / np.sqrt(4.0), 400000)
    sb = rng.normal(0.6, 1 / np.sqrt(4.0), 400000)
    d = W.delta(0, 1, sa, sb)
    m, se = np.exp(-d).mean(), np.exp(-d).std() / np.sqrt(d.size)
    assert abs(m - 1.0) < 4 * se


# --------------------------------------------------------------------------------------------------------------
# toy runs
# --------------------------------------------------------------------------------------------------------------
def _analytic_window(w, grid=np.linspace(-6, 6, 24001)):
    lp = -WIN.beta * (F(grid) + WIN.energy(w, grid))
    p = np.exp(lp - lp.max())
    p /= p.sum()
    m = (p * grid).sum()
    return m, (p * (grid - m) ** 2).sum()


def _window_chi2(S, nw=9):
    """sum of squared z-scores of the per-window mean (SE from the integrated autocorrelation time)."""
    z = []
    for w in range(nw):
        x = S["cv"][S["window"] == w]
        m, v = _analytic_window(w)
        ne = x.size / (2 * integrated_autocorr_time(x))
        z.append((x.mean() - m) / np.sqrt(v / ne))
    return float(np.sum(np.square(z))), np.array(z)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("toy")
    out = {}
    for name, kw in (("exch", dict(exchange=True)), ("flip", dict(exchange=True, rule="signflip")), ("indep", dict(exchange=False))):
        d = str(base / name)
        drivers = run_toy_group(d, WIN, F, NB, steps_per_block=20, seed=3, **kw)
        out[name] = (d, read_series(d, 9), drivers[0].stats)
    return out


def test_window_distributions_match_analytic(runs):
    chi2, z = _window_chi2(runs["exch"][1])
    assert chi2 < 35.0, z   # 9 windows: expectation 9, sd 4
    chi2i, _ = _window_chi2(runs["indep"][1])
    assert chi2i < 35.0


def test_negative_control_signflip_distorts_window_occupancy(runs):
    chi2, z = _window_chi2(runs["flip"][1])
    assert chi2 > 100.0 and np.abs(z).max() > 6.0   # near the barrier windows are wrong by many sigma
    # the wrong rule is not detectable from the swap acceptance alone: it swaps MORE
    assert np.nanmean(runs["flip"][2].acceptance()) > np.nanmean(runs["exch"][2].acceptance())
    # (the swap identity <exp(-Delta)> = 1 is informational only: a noisy estimator, see PROTOCOL A3; it is not asserted)

def test_exchange_acceptance_and_round_trips(runs):
    st = runs["exch"][2]
    acc = st.acceptance()
    assert np.nanmedian(acc) > 0.2 and np.nanmin(acc) > 0.05
    assert st.round_trips.min() >= 2
    # pooled swap identity <exp(-Delta)> = 1 (pooled over all pairs it is much less noisy than per pair)
    ident = st.sum_exp_neg_delta.sum() / st.attempts.sum()
    assert abs(ident - 1.0) < 0.15


def test_replicas_visit_all_windows(runs):
    S = runs["exch"][1]
    occ = np.array([[np.mean(S["window"][r] == w) for w in range(9)] for r in range(9)])
    assert np.abs(occ - 1 / 9).max() < 0.08
    # each block has exactly one replica per window
    for b in range(S["window"].shape[1]):
        assert sorted(S["window"][:, b].tolist()) == list(range(9))


def _pmf_error(res):
    g = np.linspace(-2.5, 2.5, 50001)
    pb, _ = np.histogram(g, bins=EDGES, weights=np.exp(-BETA * F(g)))
    Fa = -np.log(pb / pb.sum())
    dF = res["F"] - Fa
    ok = np.isfinite(dF) & (Fa < 4.0)
    return float(np.abs((dF - dF[ok].mean())[ok]).max())


def _series_by_window(S):
    return [S["cv"][S["window"] == w] for w in range(9)]


def test_mbar_and_wham_pmf_exchange_vs_independent_windows(runs):
    pm = {}
    for name in ("exch", "indep"):
        ser = _series_by_window(runs[name][1])
        pm[name] = (mbar_pmf(WIN, ser, EDGES, discard=300), wham_pmf(WIN, ser, EDGES, discard=300))
        assert _pmf_error(pm[name][0]) < 0.35 and _pmf_error(pm[name][1]) < 0.35
    # cross-check exchange against independent windows (same analysis, independent runs)
    a, b = pm["exch"][0]["F"], pm["indep"][0]["F"]
    ok = np.isfinite(a) & np.isfinite(b) & (a < 4.0)
    assert np.abs((a - b)[ok] - np.mean((a - b)[ok])).max() < 0.4
    # MBAR vs WHAM on the same data: delta-G agree within 0.5 kT (gate E5)
    m, w = pm["exch"]
    ok = np.isfinite(m["F"]) & np.isfinite(w["F"]) & (m["F"] < 4.0)
    assert np.abs(m["F"][ok] - w["F"][ok]).max() < 0.5
    # MBAR window free energies vs analytic
    g = np.linspace(-6, 6, 24001)
    fk = np.array([-np.log(np.trapezoid(np.exp(-BETA * (F(g) + WIN.energy(k, g))), g)) for k in range(9)])
    assert np.abs((m["f_k"] - fk + fk[0])).max() < 0.15
    # overlap of neighbours (gate E5: >= 0.03)
    O = m["overlap"]
    assert min(O[k, k + 1] for k in range(8)) > 0.03 and np.allclose(O.sum(axis=1), 1.0, atol=1e-6)


# --------------------------------------------------------------------------------------------------------------
# restart
# --------------------------------------------------------------------------------------------------------------
def test_restart_is_bit_exact(tmp_path):
    kw = dict(steps_per_block=10, seed=11, ckpt_every=10)
    d1, d2 = str(tmp_path / "full"), str(tmp_path / "split")
    run_toy_group(d1, WIN, F, 60, **kw)
    run_toy_group(d2, WIN, F, 60, stop_after=30, **kw)          # first part
    # a crash after block 30 loses the un-checkpointed tail: emulate by appending garbage rows beyond the checkpoint
    with open(os.path.join(d2, "series_rank3.dat"), "a") as f:
        f.write("31 3 1 123.0\n")
    drs = run_toy_group(d2, WIN, F, 60, resume=True, **kw)
    for r in range(9):
        a = open(os.path.join(d1, "series_rank%d.dat" % r)).read()
        b = open(os.path.join(d2, "series_rank%d.dat" % r)).read()
        assert a == b, r
    for name in ("assign.dat", "swaps.dat"):
        assert open(os.path.join(d1, name)).read() == open(os.path.join(d2, name)).read()
    s1 = json.load(open(os.path.join(d1, "stats.json")))["stats"]
    s2 = json.load(open(os.path.join(d2, "stats.json")))["stats"]
    assert s1 == s2


def test_resume_refuses_changed_windows(tmp_path):
    kw = dict(steps_per_block=5, seed=1, ckpt_every=5)
    d = str(tmp_path / "r")
    run_toy_group(d, WIN, F, 10, **kw)
    other = Windows(WIN.centers, 9.0, BETA)
    with pytest.raises(RuntimeError):
        run_toy_group(d, other, F, 20, resume=True, **kw)


# --------------------------------------------------------------------------------------------------------------
# symmetric traps and the force-file guard
# --------------------------------------------------------------------------------------------------------------
def test_symmetric_trap_helper_always_two_entries():
    txt = symmetric_mutual_trap_text(3, 17, 10.0, 5.0, pbc=True)
    blocks = [b for b in parse_force_blocks(txt) if b["type"] == "mutual_trap"]
    assert len(blocks) == 2
    assert {(b["particle"], b["ref_particle"]) for b in blocks} == {("3", "17"), ("17", "3")}
    assert all(float(b["stiff"]) == 10.0 and float(b["r0"]) == 5.0 and b["PBC"] == "1" and float(b["rate"]) == 0.0 for b in blocks)
    assert check_symmetric_traps(txt) == [(3, 17, 10.0, 5.0)]
    with pytest.raises(ValueError):
        symmetric_mutual_trap_text(3, 3, 10.0, 5.0)
    with pytest.raises(ValueError):
        symmetric_mutual_trap_text(3, 4, -1.0, 5.0)


def test_one_sided_or_mismatched_trap_is_refused():
    both = symmetric_mutual_trap_text(0, 14, 10.0, 5.0)
    one_sided = both.split("}\n", 1)[0] + "}\n"
    with pytest.raises(ValueError, match="one-sided"):
        check_symmetric_traps(one_sided)
    mism = both.replace("stiff = 10", "stiff = 11", 1)
    with pytest.raises(ValueError, match="one-sided"):
        check_symmetric_traps(mism)
    # an unrelated one-body force is fine
    assert check_symmetric_traps(both + "\n{\n type = trap\n particle = 2\n pos0 = 0,0,0\n stiff = 1\n rate = 0\n dir = 1,0,0\n}\n") == [(0, 14, 10.0, 5.0)]


# --------------------------------------------------------------------------------------------------------------
# standard state
# --------------------------------------------------------------------------------------------------------------
def test_standard_state_ideal_gas_limit():
    """Flat W (no interaction): K = 0 association, dG_box = -ln(V_b/V_u) and dG_std - dG_box = -ln(V_box/V0)."""
    r = np.linspace(0.0025, 20.0, 4000)
    Fr = -np.log(4 * np.pi * r ** 2)           # PMF of a free pair, W = const
    res = binding_free_energy(r, Fr + 0.0, r_bound=2.0, box_L=60.0)
    assert res["Zb"] == pytest.approx(4 / 3 * np.pi * 2.0 ** 3, rel=1e-2)
    assert res["Zu"] == pytest.approx(60.0 ** 3 - 4 / 3 * np.pi * 2.0 ** 3, rel=1e-2)
    assert res["correction"] == pytest.approx(-np.log(60.0 ** 3 / V0_SU3))
    assert V0_SU3 == pytest.approx(2.687, abs=0.01)
    with pytest.raises(ValueError):
        binding_free_energy(np.linspace(0.05, 40.0, 100), np.zeros(100), 2.0, 60.0)


# --------------------------------------------------------------------------------------------------------------
# process-based local communicator (used on one node when mpi4py is not available)
# --------------------------------------------------------------------------------------------------------------
def _proc_worker(rank, group, q):
    c = group.comm(rank)
    a = c.allgather([rank * 1.5, rank + 0.25])
    b = c.allgather([float(a[:, 0].sum())])
    q.put((rank, a.tolist(), b.tolist()))


def test_local_group_processes_allgather():
    import multiprocessing as mp
    from umbrex_core import LocalGroup
    ctx = mp.get_context("spawn")
    group = LocalGroup(3, processes=True, timeout=60, ctx=ctx)
    q = ctx.Queue()
    ps = [ctx.Process(target=_proc_worker, args=(r, group, q)) for r in range(3)]
    [p.start() for p in ps]
    res = sorted(q.get(timeout=60) for _ in range(3))
    [p.join(30) for p in ps]
    for rank, a, b in res:
        assert a == [[0.0, 0.25], [1.5, 1.25], [3.0, 2.25]]
        assert b == [[4.5], [4.5], [4.5]]


# --------------------------------------------------------------------------------------------------------------
# joint restraint of several distances
# --------------------------------------------------------------------------------------------------------------
def test_joint_delta_is_sum_and_reduces_to_single():
    W = Windows([0.0, 1.0, 2.5], [2.0, 3.5, 1.2], 0.7)
    rng = np.random.default_rng(4)
    da, db = rng.normal(1.0, 1.0, 4), rng.normal(1.5, 1.0, 4)
    for wa, wb in ((0, 1), (1, 2), (0, 2)):
        d = W.delta_joint(wa, wb, da, db)
        assert d == pytest.approx(sum(W.delta(wa, wb, x, y) for x, y in zip(da, db)))
        assert d == pytest.approx(W.delta_joint(wb, wa, db, da))        # symmetric under swap
    assert W.delta_joint(0, 1, [0.3], [1.9]) == pytest.approx(W.delta(0, 1, 0.3, 1.9))
    # exchange_step accepts a (replicas, m) array and equals the scalar call for m = 1
    cv = rng.normal(0, 1.5, 9)
    Wn = Windows(np.linspace(-2, 2, 9), 8.0, 1.0)
    a1, _ = exchange_step(Wn, np.arange(9), cv, 4, 3)
    a2, _ = exchange_step(Wn, np.arange(9), cv[:, None], 4, 3)
    assert np.array_equal(a1, a2)
    # reference numbers shared with the C++ self-test
    assert W.delta_joint(0, 2, [0.3, 1.1], [-1.2, 2.0]) == pytest.approx(W.delta(0, 2, 0.3, -1.2) + W.delta(0, 2, 1.1, 2.0))
