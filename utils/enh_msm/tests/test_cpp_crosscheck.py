"""Cross-check of the C++ tool oxDNA_msm against the Python reference on identical discrete
trajectories.  Set OXDNA_MSM=/path/to/oxDNA_msm (skipped otherwise).

Deterministic quantities (counts-based: stationary distribution, eigenvalues, implied timescales,
Chapman-Kolmogorov predictions and estimates, TPT numbers) must agree to 1e-7 (both use the same
fixed-point MLE with tolerance 1e-11); bootstrap standard errors use different random streams and must
agree statistically (ratio within 0.6 - 1.7 for 100 replicates)."""
import os
import subprocess

import numpy as np
import pytest

import enh_msm as E
from synth import hidden_cycle_observed, metastable_t, reversibilise, sample_chain

BIN = os.environ.get("OXDNA_MSM")
pytestmark = pytest.mark.skipif(not BIN or not os.path.exists(BIN), reason="OXDNA_MSM not set")


def run_cpp(tmp_path, dtrajs, lags, extra="", boot=100):
    f = tmp_path / "dtrajs.txt"
    f.write_text("\n".join(" ".join(map(str, d)) for d in dtrajs) + "\n")
    inp = tmp_path / "input"
    inp.write_text(f"mode = analyse\ndtraj_file = {f}\nlags = {','.join(map(str, lags))}\nn_bootstrap = {boot}\n"
                   f"ck_bootstrap = 60\noutput = {tmp_path / 'out'}\nn_threads = 4\nseed = 3\n{extra}")
    subprocess.run([BIN, str(inp)], check=True, capture_output=True)
    res = {}
    for line in (tmp_path / "out.txt").read_text().splitlines():
        k, *v = line.split()
        res.setdefault(k, []).append(v)
    return res


def arr(res, key):
    return np.array([float(x) for x in res[key][0]])


def test_markov_chain_matches_python(tmp_path):
    t = reversibilise(metastable_t())
    d = sample_chain(t, 200, 250, np.random.default_rng(21))
    lags = [1, 2, 4, 8]
    res = run_cpp(tmp_path, d, lags, "set_a_states = 0,1,2\nset_b_states = 3,4\nanalysis_lag = 2\n")
    for lag in lags:
        m = E.MSM.estimate(d, lag)
        assert np.abs(arr(res, f"lag.{lag}.eigenvalues") - m.eigenvalues(4)).max() < 1e-7
    its = E.implied_timescales(d, lags, k=3, n_boot=100, seed=1)
    for a, lag in enumerate(lags):
        assert np.allclose(arr(res, f"lag.{lag}.timescales"), its["its"][a], rtol=1e-7)
        ratio = arr(res, f"lag.{lag}.timescales_se") / its["se"][a]
        assert np.all((ratio > 0.6) & (ratio < 1.7)), (lag, ratio)
    m = E.MSM.estimate(d, 2)
    assert np.abs(arr(res, "stationary_distribution") - m.pi_full()).max() < 1e-7
    sets = E.metastable_sets(m, 2)
    ck = E.chapman_kolmogorov(d, 2, sets, 4, 60, seed=1)
    for s in range(2):
        assert np.abs(arr(res, f"lag.2.ck_meta.pred.set{s}") - ck["pred"][s]).max() < 1e-7
        assert np.abs(arr(res, f"lag.2.ck_meta.est.set{s}") - ck["est"][s]).max() < 1e-7
    assert int(res["lag.2.M2_meta"][0][0]) == int(ck["passed"]) == 1
    # TPT numbers
    ia = [list(m.active_set).index(s) for s in (0, 1, 2)]
    ib = [list(m.active_set).index(s) for s in (3, 4)]
    r = E.tpt_rates(m.transition_matrix, m.pi, ia, ib, m.lag_time)
    r2 = E.tpt_rates(m.transition_matrix, m.pi, ib, ia, m.lag_time)
    assert abs(float(res["mfpt_AB"][0][0]) - r["mfpt_hit"]) < 1e-6 * r["mfpt_hit"]
    assert abs(float(res["mfpt_BA"][0][0]) - r2["mfpt_hit"]) < 1e-6 * r2["mfpt_hit"]
    dg = -np.log(m.pi[ia].sum() / m.pi[ib].sum())
    assert abs(float(res["dG_AB"][0][0]) - dg) < 1e-8
    lo, hi = arr(res, "dG_AB_ci95")
    assert lo < dg < hi


def test_non_markovian_chain_fails_ck_in_cpp(tmp_path):
    """Negative control carried over to the C++ build."""
    d = hidden_cycle_observed(200, 250, np.random.default_rng(1))
    res = run_cpp(tmp_path, d, [1, 2, 10], "set_a_states = 0\nset_b_states = 1\n")
    assert int(res["lag.1.M2_meta"][0][0]) == 0 and int(res["lag.2.M2_meta"][0][0]) == 0
    assert int(res["lag.1.M2_sets"][0][0]) == 0 and int(res["lag.2.M2_sets"][0][0]) == 0
    assert int(res["lag.10.M2_sets"][0][0]) == 1
    pcheck = E.chapman_kolmogorov(d, 1, [[0], [1]], 4, 60, seed=1)
    assert not pcheck["passed"]
    assert np.abs(arr(res, "lag.1.ck_sets.diff.set0") - pcheck["diff"][0]).max() < 1e-7


def test_stuck_flagged_in_cpp(tmp_path):
    t = np.zeros((6, 6))
    blk = [[0.9, 0.1, 0], [0.1, 0.8, 0.1], [0, 0.1, 0.9]]
    t[:3, :3] = blk
    t[3:, 3:] = blk
    d = sample_chain(t, 100, 200, np.random.default_rng(0), start=np.repeat([0, 3], 50))
    res = run_cpp(tmp_path, d, [2, 4], "set_a_states = 0,1,2\nset_b_states = 3,4,5\nanalysis_lag = 2\n", boot=20)
    assert res["stuck_ok"][0][0] == "0"
    flags = [x[0] for x in res["stuck_flag"]]
    assert "error:disconnected" in flags and "error:few_crossings" in flags


# ----------------------------------------------------------------------------- adaptive driver of the C++ tool
FAKE_OXDNA = """#!/bin/bash
# fake oxDNA: obs.dat (4 rows: step hb e2e) and a 3-frame trajectory of 2 particles; records the GPU assignment
seed=$(sed -n 's/^seed = //p' "$1")
echo "$CUDA_VISIBLE_DEVICES" > gpu.txt
test -f start.conf || exit 4
: > obs.dat; : > trajectory.dat
for i in 0 1 2 3; do echo "$((i*100)) $(( (seed + i) % 3 )) $(( (seed * (i+1)) % 5 ))" >> obs.dat; done
for i in 1 2 3; do printf "t = $((i*100))\\nb = 10 10 10\\nE = 0 0 0\\n0 0 0 1 0 0 0 0 1 0 0 0 0 0 0\\n1 0 0 1 0 0 0 0 1 0 0 0 0 0 0\\n" >> trajectory.dat; done
"""


def make_fake_world(tmp_path):
    fake = tmp_path / "fake_oxdna.sh"
    fake.write_text(FAKE_OXDNA)
    fake.chmod(0o755)
    (tmp_path / "top.top").write_text("2 1\n1 A -1 1\n1 T 0 -1\n")
    (tmp_path / "template.in").write_text("seed = @SEED@\nsteps = @STEPS@\nconf_file = @CONF@\nT = @TEMP@\n")
    seeds = []
    for k in range(3):
        d = tmp_path / "seedrun" / f"s{k}"
        d.mkdir(parents=True)
        (d / "obs.dat").write_text("\n".join(f"{i * 100} {(k + i) % 3} {(k * (i + 1)) % 5}" for i in range(4)) + "\n")
        (d / "trajectory.dat").write_text("".join(
            f"t = {i * 100}\nb = 10 10 10\nE = 0 0 0\n0 0 0 1 0 0 0 0 1 0 0 0 0 0 0\n1 0 0 1 0 0 0 0 1 0 0 0 0 0 0\n" for i in range(1, 4)))
        seeds.append(str(d))
    (tmp_path / "seeds.txt").write_text("\n".join(seeds) + "\n")
    return fake


def adaptive_input(tmp_path, fake, extra):
    return (f"mode = adaptive\noxdna_binary = {fake}\ntemplate_input = {tmp_path / 'template.in'}\nsubstitute_TEMP = 340K\n"
            f"topology = {tmp_path / 'top.top'}\nworkdir = {tmp_path / 'campaign'}\nseed_run_list = {tmp_path / 'seeds.txt'}\n"
            f"rounds = 2\nruns_per_round = 8\nsteps_per_run = 1000\nobs_columns = 1,2\nobs_skip_rows = 1\nn_clusters = 4\nn_threads = 2\nseed = 3\nnice = 0\n{extra}")


def test_cpp_adaptive_local_farm_gpu_slots_and_resume(tmp_path):
    fake = make_fake_world(tmp_path)
    inp = tmp_path / "input"
    inp.write_text(adaptive_input(tmp_path, fake, "n_workers = 2\ngpus = 0,1\nruns_per_gpu = 2\nstrategy = least_counts\n").replace("seed = 3", "seed = 20261228"))
    r = subprocess.run([BIN, str(inp)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    runs = (tmp_path / "campaign" / "runs.list").read_text().splitlines()
    assert len(runs) == 3 + 16
    gpus = [(d / "gpu.txt").read_text().strip() for d in sorted((tmp_path / "campaign").glob("r*/run*"))]
    assert set(gpus) <= {"0", "1"} and len(gpus) == 16  # slots 0,1 -> GPU 0; slots 2,3 -> GPU 1
    first = sorted((tmp_path / "campaign").glob("r0000/run*"))[0]
    assert "seed = " in (first / "input").read_text() and "340K" in (first / "input").read_text()
    assert (first / "start.conf").read_text().startswith("t = ")
    # regression: a large campaign seed must still give oxDNA seeds inside the 32-bit range of the `seed` key
    seeds = [int(l.split("=")[1]) for d in (tmp_path / "campaign").glob("r*/run*") for l in (d / "input").read_text().splitlines() if l.startswith("seed")]
    assert len(seeds) == 16 and max(seeds) < 2 ** 31 and len(set(seeds)) == 16
    r2 = subprocess.run([BIN, str(inp)], capture_output=True, text=True)  # resume: nothing left to do
    assert r2.returncode == 0 and len((tmp_path / "campaign" / "runs.list").read_text().splitlines()) == 19


def test_cpp_adaptive_failure_and_placeholder_errors(tmp_path):
    fake = make_fake_world(tmp_path)
    (tmp_path / "template.in").write_text("seed = @SEED@\nsteps = @STEPS@\nconf_file = @CONF@\nT = @FORGOTTEN@\n")
    inp = tmp_path / "input"
    inp.write_text(adaptive_input(tmp_path, fake, "n_workers = 2\n"))
    r = subprocess.run([BIN, str(inp)], capture_output=True, text=True)
    assert r.returncode != 0 and "FORGOTTEN" in r.stderr
    (tmp_path / "template.in").write_text("seed = @SEED@\nsteps = @STEPS@\nconf_file = @CONF@\nT = @TEMP@\n")
    import shutil
    shutil.rmtree(tmp_path / "campaign", ignore_errors=True)
    bad = tmp_path / "bad.sh"
    bad.write_text("#!/bin/bash\nexit 3\n")
    bad.chmod(0o755)
    inp.write_text(adaptive_input(tmp_path, bad, "n_workers = 2\n"))
    r = subprocess.run([BIN, str(inp)], capture_output=True, text=True)
    assert r.returncode != 0 and "failed" in r.stderr


def test_cpp_adaptive_commands_launcher(tmp_path):
    import time
    fake = make_fake_world(tmp_path)
    inp = tmp_path / "input"
    inp.write_text(adaptive_input(tmp_path, fake, "launcher = commands\nstrategy = population\n").replace("rounds = 2", "rounds = 1"))
    proc = subprocess.Popen([BIN, str(inp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    jobs = tmp_path / "campaign" / "r0000" / "jobs.txt"
    for _ in range(100):
        if jobs.exists() and jobs.stat().st_size > 0:
            break
        time.sleep(0.1)
    assert jobs.exists()
    time.sleep(0.3)
    lines = jobs.read_text().splitlines()
    assert len(lines) == 8 and all(l.startswith("cd ") and l.endswith("touch done") for l in lines)
    subprocess.run(["bash", str(jobs)], check=True)  # what a job array or an MPI farm would do
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
