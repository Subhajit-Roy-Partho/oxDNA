#!/usr/bin/env python3
"""Short speed benchmark, Python reference vs C++ oxDNA_msm, on a synthetic data set with a known
metastable structure (60 states in 3 wells, 3-D features = state position + noise).

  bench_msm.py --binary build/bin/oxDNA_msm --work dir [--trajs 2000 --length 100 --threads 1,4]

Stages timed identically on both sides: k-means fit (60 clusters), implied timescales
(lags 4, 8, 16; bootstrap n_boot), Chapman-Kolmogorov test with the metastable sets at the same lags
(k_max 4, bootstrap n_boot).  Not a production-length run: the whole benchmark takes a few minutes.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import enh_msm as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--binary", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--trajs", type=int, default=2000)
ap.add_argument("--length", type=int, default=100)
ap.add_argument("--threads", default="1,4")
ap.add_argument("--boot", type=int, default=30)
ap.add_argument("--out", default=None)
a = ap.parse_args()
work = Path(a.work)
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

# 60-state chain: 3 wells of 20 states, nearest-neighbour hopping inside a well, rare hops between wells
n = 60
T = np.zeros((n, n))
for i in range(n):
    for j in (i - 1, i + 1):
        if 0 <= j < n and i // 20 == j // 20:
            T[i, j] = 0.08
T[19, 20] = T[20, 19] = T[39, 40] = T[40, 39] = 0.004
T += np.diag(1 - T.sum(1))
cum = np.cumsum(T, axis=1)
x = rng.integers(0, n, a.trajs)
states = np.empty((a.trajs, a.length), int)
states[:, 0] = x
u = rng.random((a.trajs, a.length - 1))
for k in range(1, a.length):
    x = (u[:, k - 1][:, None] > cum[x]).sum(1)
    states[:, k] = x
pos = rng.normal(size=(n, 3)) * 0.3 + np.array([[w * 4.0, 0, 0] for w in (np.arange(n) // 20)]) + rng.normal(size=(n, 3)) * 0.5
feats = [pos[s] + 0.12 * rng.normal(size=(a.length, 3)) for s in states]
with open(work / "features.txt", "w") as f:
    for i, ft in enumerate(feats):
        for row in ft:
            f.write(f"{i} {row[0]:.8g} {row[1]:.8g} {row[2]:.8g}\n")
lags = [4, 8, 16]
res = dict(n_trajs=a.trajs, n_frames=a.trajs * a.length, boot=a.boot, lags=lags)

# Python reference, single thread
t0 = time.time()
disc = E.KMeansDiscretizer(60, seed=3).fit(feats)
t_km = time.time() - t0
d = disc.assign(feats)
t0 = time.time()
its = E.implied_timescales(d, lags, k=3, n_boot=a.boot, seed=1)
t_its = time.time() - t0
t0 = time.time()
cks = []
for lag in lags:
    m = E.MSM.estimate(d, lag, n_states=disc.n_states)
    cks.append(E.chapman_kolmogorov(d, lag, E.metastable_sets(m, 2), 4, a.boot, seed=1)["passed"])
t_ck = time.time() - t0
res["python"] = dict(kmeans_s=t_km, its_s=t_its, ck_s=t_ck, total_s=t_km + t_its + t_ck, its_lag8=its["its"][1].tolist(), ck_passed=cks)

for th in [int(x) for x in a.threads.split(",")]:
    inp = work / f"cpp_t{th}.in"
    inp.write_text(f"mode = analyse\nfeature_matrix_file = {work / 'features.txt'}\nn_clusters = 60\nlags = {','.join(map(str, lags))}\n"
                   f"n_bootstrap = {a.boot}\nck_bootstrap = {a.boot}\nn_threads = {th}\nseed = 3\noutput = {work / f'cpp_t{th}'}\n")
    t0 = time.time()
    subprocess.run([a.binary, str(inp)], check=True, capture_output=True)
    wall = time.time() - t0
    o = {}
    for line in (work / f"cpp_t{th}.txt").read_text().splitlines():
        k, *v = line.split()
        o[k] = v
    res[f"cpp_threads_{th}"] = dict(total_wall_s=wall, kmeans_s=float(o["time.kmeans_fit_s"][0]), its_s=float(o["time.its_s"][0]),
                                    ck_s=float(o["time.ck_meta_total_s"][0]), its_lag8=[float(x) for x in o["lag.8.timescales"]],
                                    ck_passed=[int(o[f"lag.{l}.M2_meta"][0]) for l in lags], mle_iterations=int(o["mle_iterations"][0]))
res["speedup_vs_python"] = {k: {s: res["python"][s] / v[s] for s in ("kmeans_s", "its_s", "ck_s")} for k, v in res.items() if k.startswith("cpp_threads")}
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
