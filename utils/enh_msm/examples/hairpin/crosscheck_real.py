#!/usr/bin/env python3
"""Python reference vs C++ oxDNA_msm on the same oxDNA data (the 200 seed runs of the hairpin campaign).

  crosscheck_real.py --base prod340 --binary build_msm/bin/oxDNA_msm --threads 4 --out report.json

1. feature arrays: C++ (obs columns + Kabsch RMSD from trajectory.dat) vs Python (seed_round.pkl)
2. same labels: the Python k-means labels are fed to the C++ tool (dtraj mode); eigenvalues, timescales, CK, TPT agree to 1e-7
3. independent k-means in both: dG, MFPT and timescales agree within their bootstrap intervals
4. wall-clock of every step, Python single thread vs C++ with --threads
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import enh_msm as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--binary", required=True)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", required=True)
ap.add_argument("--state", default=None, help="state.pkl of an arm instead of the seed round (all its runs)")
a = ap.parse_args()
base = Path(a.base)
work = Path(a.out).with_suffix("")
work.mkdir(exist_ok=True)
res = {}


def cpp(name, text):
    inp = work / f"{name}.in"
    inp.write_text(text + f"\noutput = {work / name}\nn_threads = {a.threads}\nseed = 3\n")
    t0 = time.time()
    subprocess.run([a.binary, str(inp)], check=True, capture_output=True)
    dt = time.time() - t0
    out = {}
    for line in (work / f"{name}.txt").read_text().splitlines():
        k, *v = line.split()
        out.setdefault(k, []).append(v)
    return out, dt


def arr(o, k):
    return np.array([float(x) for x in o[k][0]])


seed = pickle.load(open(a.state, "rb"))["results"] if a.state else pickle.load(open(base / "seed_round.pkl", "rb"))
runs = sorted(r.meta["dir"] for r in seed)
(work / "runs.list").write_text("\n".join(runs) + "\n")
feats = [r.features for r in seed]
lags = [2, 4, 8, 16, 32]
dt_frame = 2500

common = (f"mode = analyse\nrun_list = {work / 'runs.list'}\nobs_columns = 1,2\nobs_skip_rows = 1\ntrajectory_file = trajectory.dat\n"
          f"topology = {HERE / 'initial.top'}\nrmsd_reference = {base / 'native.conf'}\nn_clusters = 100\nlags = {','.join(map(str, lags))}\n"
          f"frame_dt = {dt_frame}\nset_feature = 0\nset_a_min = 4.5\nset_b_max = 1.5\nn_bootstrap = 100\nck_bootstrap = 60\n")
o1, t_cpp_full = cpp("cpp_full", common + f"dump_features = {work / 'feat.txt'}\n")
res["cpp_full_wall_s"] = t_cpp_full

# 1. features
fd = np.loadtxt(work / "feat.txt")
# order of runs in the C++ run list = sorted dirs; map python results by dir
by_dir = {r.meta["dir"]: r.features for r in seed}
py = np.concatenate([by_dir[d] for d in runs])
res["features_max_abs_diff"] = float(np.abs(fd[:, 2:] - py).max())
res["n_frames"] = int(len(py))

# 3. independent k-means, Python
t0 = time.time()
disc = E.KMeansDiscretizer(100, seed=3).fit([by_dir[d] for d in runs])
t_km_py = time.time() - t0
dtr = disc.assign([by_dir[d] for d in runs])
c = disc.centers_ * disc.scale_
F = np.where(c[:, 0] >= 4.5)[0]
U = np.where(c[:, 0] <= 1.5)[0]
t0 = time.time()
its = E.implied_timescales(dtr, lags, k=3, n_boot=100, dt=dt_frame, seed=1)
t_its_py = time.time() - t0
t0 = time.time()
ck = E.chapman_kolmogorov(dtr, 8, [F, U], 4, 60, dt=dt_frame, seed=1)
t_ck_py = time.time() - t0
m = E.MSM.estimate(dtr, 8, dt_frame, n_states=disc.n_states)
idx = {s: i for i, s in enumerate(m.active_set)}
f_ = [idx[s] for s in F if s in idx]
u_ = [idx[s] for s in U if s in idx]
dg_py = float(-np.log(m.pi[f_].sum() / m.pi[u_].sum()))
res["python"] = dict(kmeans_s=t_km_py, its_boot100_s=t_its_py, ck_boot60_s=t_ck_py, dG_FU_lag8=dg_py,
                     its_lag8=m.timescales(3).tolist(), inertia=float(disc.inertia_))
res["cpp_independent_kmeans"] = dict(kmeans_inertia=float(o1["kmeans_inertia"][0][0]), dG_AB_lag8=None)
res["cpp_independent_kmeans"]["analysis_lag"] = int(o1["analysis_lag"][0][0])
res["cpp_independent_kmeans"]["its_lag8"] = arr(o1, "lag.8.timescales").tolist()
res["cpp_independent_kmeans"]["its_lag8_se"] = arr(o1, "lag.8.timescales_se").tolist()
res["python"]["its_lag8_se"] = its["se"][lags.index(8)].tolist()

# 2. same labels into C++ (dtraj mode)
(work / "dtrajs.txt").write_text("\n".join(" ".join(map(str, d)) for d in dtr) + "\n")
o2, t_cpp_dtraj = cpp("cpp_dtraj", f"mode = analyse\ndtraj_file = {work / 'dtrajs.txt'}\nlags = {','.join(map(str, lags))}\nframe_dt = {dt_frame}\n"
                      f"set_a_states = {','.join(map(str, F))}\nset_b_states = {','.join(map(str, U))}\nanalysis_lag = 8\nn_bootstrap = 100\nck_bootstrap = 60\n")
res["cpp_dtraj_wall_s"] = t_cpp_dtraj
dev = {}
for a_, lag in enumerate(lags):
    mm = E.MSM.estimate(dtr, lag, dt_frame, n_states=disc.n_states)
    dev[f"eig_lag{lag}"] = float(np.abs(arr(o2, f"lag.{lag}.eigenvalues") - mm.eigenvalues(4)).max())
    dev[f"its_lag{lag}"] = float(np.nanmax(np.abs(arr(o2, f"lag.{lag}.timescales") / its["its"][a_] - 1)))
dev["pi"] = float(np.abs(arr(o2, "stationary_distribution") - m.pi_full()).max())
dev["dG"] = abs(float(o2["dG_AB"][0][0]) - dg_py)
r1 = E.tpt_rates(m.transition_matrix, m.pi, f_, u_, m.lag_time)
dev["mfpt_FU_rel"] = abs(float(o2["mfpt_AB"][0][0]) / r1["mfpt_hit"] - 1)
dev["ck_sets_pred"] = float(np.abs(arr(o2, "lag.8.ck_sets.diff.set0") - ck["diff"][0]).max())
res["same_labels_deviation"] = dev
res["bootstrap_dG_ci95_cpp_same_labels"] = arr(o2, "dG_AB_ci95").tolist()
res["analysis_lag_rule_cpp_same_labels"] = [int(o2["analysis_lag_rule_satisfied"][0][0]), int(o2["analysis_lag"][0][0])]
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
