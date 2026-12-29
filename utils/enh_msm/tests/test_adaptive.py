"""Adaptive driver: selection rules, accounting, runner plumbing, and the benchmark against
non-adaptive start rules on a synthetic simulator with a known stationary distribution."""
import os
import stat

import numpy as np
import pytest

import enh_msm as E
from enh_msm.adaptive import RunResult


# ----------------------------------------------------------------------------- selection rules
def test_least_counts_equalises_and_skips_empty_states():
    rng = np.random.default_rng(0)
    counts = np.array([100, 5, 0, 50, 1])
    picks = E.select_starts("least_counts", counts, 60, rng)
    assert 2 not in picks  # a state without frames cannot start a run
    got = np.bincount(picks, minlength=5)
    final = counts + got
    # the two lowest states are raised to a common level (33), the 50- and 100-frame states are not touched
    assert got[0] == 0 and got[3] == 0 and got.sum() == 60
    assert abs(final[1] - final[4]) <= 1 and final[1] >= 32


def test_inverse_counts_and_population_frequencies():
    rng = np.random.default_rng(1)
    counts = np.array([10.0, 20.0, 40.0])
    inv = np.bincount(E.select_starts("inverse_counts", counts, 60000, rng), minlength=3) / 60000
    w = 1 / counts
    assert np.allclose(inv, w / w.sum(), atol=0.01)
    pop = np.bincount(E.select_starts("population", counts, 60000, rng), minlength=3) / 60000
    assert np.allclose(pop, counts / counts.sum(), atol=0.01)


def test_unknown_strategy_and_no_state_raise():
    with pytest.raises(ValueError):
        E.select_starts("bogus", np.array([1, 2]), 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        E.select_starts("least_counts", np.zeros(3), 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        E.AdaptiveDriver(None, 3, 1, strategy="bogus")


# ----------------------------------------------------------------------------- synthetic simulator
def funnel(n=30, down=0.3, up=0.24):
    """Birth-death chain with a drift to state 0 (stationary pi_i ~ (up/down)^i): short runs from the
    bottom essentially never reach the far states, as in short oxDNA runs started in the folded basin."""
    t = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            t[i, i - 1] = down
        if i < n - 1:
            t[i, i + 1] = up
        t[i, i] = 1 - t[i].sum()
    pi = (up / down) ** np.arange(n)
    return t, pi / pi.sum()


def make_sim(t):
    cum = np.cumsum(t, axis=1)

    def sim(x0, n_steps, rng):
        x = int(round(float(x0[0])))
        out = [x]
        u = rng.random(n_steps)
        for k in range(n_steps):
            x = int((u[k] > cum[x]).sum())
            out.append(x)
        return np.array(out, float)[:, None]
    return sim


def run_strategy(strategy, seed, t, pi, rounds=10, runs=10, length=30):
    n = len(t)
    runner = E.FunctionRunner(make_sim(t), length)
    drv = E.AdaptiveDriver(runner, n, lag=1, strategy=strategy, runs_per_round=runs, seed=seed,
                           scale="none", refit_every=1)
    drv.add(runner.run([np.array([0.0])] * 3, [seed * 7 + 1, seed * 7 + 2, seed * 7 + 3], -1))
    drv.run(rounds)
    m = drv.msm()
    centres = np.round(drv.disc.centers_[:, 0]).astype(int)
    est = np.full(n, 1e-12)
    pf = m.pi_full()
    for k, c in enumerate(centres):
        est[c] = max(pf[k], 1e-12)
    return float(np.mean(np.abs(np.log10(est / pi)))), drv


def test_adaptive_beats_non_adaptive_starts_at_equal_budget():
    """MEASURED benchmark (8 seeds, 3 seed runs from the funnel bottom + 10 rounds x 10 runs x 30 steps).
    Error = mean |log10(pi_est / pi_true)| over all 30 states (undiscovered states count as 1e-12)."""
    t, pi = funnel()
    errs = {}
    frames = {}
    for strat in ("least_counts", "inverse_counts", "uniform_states", "population", "initial"):
        r = [run_strategy(strat, s, t, pi) for s in range(1, 9)]
        errs[strat] = np.mean([e for e, _ in r])
        frames[strat] = {d.frames_total for _, d in r}
    assert len({tuple(f) for f in frames.values()}) == 1, "budgets differ"  # same number of frames
    print({k: round(v, 3) for k, v in errs.items()})
    assert errs["least_counts"] < 0.5 * errs["population"]
    assert errs["least_counts"] < 0.5 * errs["initial"]
    assert errs["least_counts"] < errs["uniform_states"]
    assert errs["least_counts"] < 0.6  # absolute: within a factor ~4 of the true pi on average


def test_driver_accounting_and_contract():
    t, pi = funnel(8, 0.3, 0.2)
    runner = E.FunctionRunner(make_sim(t), 20)
    seen = []
    drv = E.AdaptiveDriver(runner, 8, 1, runs_per_round=5, seed=3, scale="none", refit_every=1,
                           callback=lambda d, r: seen.append((r, d.frames_total)))
    drv.add(runner.run([np.array([0.0])] * 2, [1, 2], -1))
    f0 = drv.frames_total
    hist = drv.run(4)
    assert [h["round"] for h in hist] == [0, 1, 2, 3]
    assert drv.frames_total == f0 + 4 * 5 * 21 and hist[-1]["frames"] == drv.frames_total
    assert hist[-1]["steps"] == (2 + 20) * 20 and len(drv.results) == 2 + 20
    assert [s[0] for s in seen] == [0, 1, 2, 3]
    assert all(r.meta["round"] >= 0 for r in drv.results[2:])
    # run() budget stops early
    drv2 = E.AdaptiveDriver(runner, 8, 1, runs_per_round=5, seed=3, scale="none")
    drv2.add(runner.run([np.array([0.0])] * 2, [1, 2], -1))
    assert len(drv2.run(50, budget_frames=200)) <= 2
    bad = RunResult(np.zeros((3, 1)), [0, 1])
    with pytest.raises(ValueError, match="one entry per frame"):
        drv2.add([bad])


# ----------------------------------------------------------------------------- subprocess runner
FAKE = """#!/bin/sh
# fake oxDNA: parse seed/steps from the input, write a short obs file, fail if seed is negative
seed=$(sed -n 's/^seed = //p' "$1")
steps=$(sed -n 's/^steps = //p' "$1")
[ "$seed" -lt 0 ] && { echo "boom" >&2; exit 3; }
test -f start.conf || exit 4
i=0
: > obs.dat
while [ $i -le 3 ]; do echo "$i $((seed % 5)) $steps" >> obs.dat; i=$((i+1)); done
"""


def _fake_binary(tmp_path):
    b = tmp_path / "fakeox"
    b.write_text(FAKE)
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    return b


def _feat(run_dir, start):
    a = np.loadtxt(run_dir / "obs.dat")
    return a[:, 1:2], [(str(run_dir), i) for i in range(len(a))]


class _Start:
    def __init__(self, tag):
        self.tag = tag


def test_oxdna_runner_plumbing(tmp_path):
    tpl = "seed = @SEED@\nsteps = @STEPS@\nconf_file = @CONF@\nT = @TEMP@\n"
    r = E.OxDNARunner(_fake_binary(tmp_path), tpl, tmp_path / "runs", _feat, steps=1000, extra={"TEMP": "300K"},
                      n_workers=3, nice=0, start_writer=lambda s, p: open(p, "w").write(s.tag))
    res = r.run([_Start("a"), _Start("b"), _Start("c")], [11, 12, 13], round_id=2)
    assert [x.meta["seed"] for x in res] == [11, 12, 13]
    assert [float(x.features[0, 0]) for x in res] == [1.0, 2.0, 3.0]
    d = tmp_path / "runs" / "r0002" / "run00001_12"
    assert (d / "input").read_text().count("12") >= 1 and "300K" in (d / "input").read_text()
    assert (d / "start.conf").read_text() == "b"
    with pytest.raises(RuntimeError, match="exit 3"):
        r.run([_Start("a")], [-1], 0)
    with pytest.raises(ValueError, match="placeholder"):
        E.OxDNARunner(_fake_binary(tmp_path), "seed = @SEED@\n", tmp_path, _feat, 1)
    r2 = E.OxDNARunner(_fake_binary(tmp_path), tpl + "x = @FORGOTTEN@\n", tmp_path / "r2", _feat, 10, extra={"TEMP": "1"},
                       nice=0, start_writer=lambda s, p: open(p, "w").write("x"))
    with pytest.raises(ValueError, match="unreplaced"):
        r2.run([_Start("a")], [1], 0)


def test_driver_with_subprocess_runner_end_to_end(tmp_path):
    tpl = "seed = @SEED@\nsteps = @STEPS@\nconf_file = @CONF@\n"
    r = E.OxDNARunner(_fake_binary(tmp_path), tpl, tmp_path / "runs", _feat, steps=10, n_workers=2, nice=0,
                      start_writer=lambda s, p: open(p, "w").write("x"))
    drv = E.AdaptiveDriver(r, 3, 1, runs_per_round=4, seed=1, scale="none")
    drv.add(r.run([_Start("0")] * 3, [100, 101, 102], -1))
    drv.run(2)
    assert drv.frames_total == (3 + 8) * 4 and drv.steps_total == 11 * 10
