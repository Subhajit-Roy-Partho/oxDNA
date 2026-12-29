#!/usr/bin/env python3
"""Evaluation of an engine-toy run (PROTOCOL L0b): per-window mean chi2 against the analytic moments, MBAR/WHAM PMF against the analytic PMF, swap gates.
    eval_l0b.py RUN_DIR ANALYTIC_JSON [--discard 100]   (exit code 0 = the pass criteria of the protocol hold)"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from umbrex_core import Windows, read_series
from umbrex_analysis import integrated_autocorr_time, mbar_pmf, wham_pmf

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("analytic")
ap.add_argument("--discard", type=int, default=100, help="blocks discarded (the equilibration blocks without exchange plus a margin)")
ap.add_argument("--json", default=None)
a = ap.parse_args()
st = json.load(open(os.path.join(a.run, "stats.json")))
W = Windows.from_dict(st["windows"]); n = len(W)
ana = json.load(open(a.analytic))
S = read_series(a.run, n)
ser = [S["cv"][S["window"] == w][a.discard:] for w in range(n)]
# S["cv"][S["window"]==w] is ordered by replica within a block: rebuild by block instead (one replica per window and block)
ser = []
for w in range(n):
    x = np.empty(S["cv"].shape[1])
    for r in range(n):
        m = S["window"][r] == w
        x[m] = S["cv"][r][m]
    ser.append(x[a.discard:])
chi2, zmax = 0.0, 0.0
for w in range(n):
    x = ser[w]; tau = integrated_autocorr_time(x); ne = x.size / (2 * tau)
    z = (x.mean() - ana["windows"][w]["mean"]) / np.sqrt(ana["windows"][w]["var"] / ne)
    chi2 += z * z; zmax = max(zmax, abs(z))
edges = np.array(ana["edges"]); Fa = np.array(ana["F_bins"]); Fa = Fa - np.nanmin(Fa[np.isfinite(Fa)])
mb = mbar_pmf(W, ser, edges); wh = wham_pmf(W, ser, edges)
ok = np.isfinite(mb["F"]) & np.isfinite(Fa) & (Fa < 4.0)
dm = (mb["F"] - Fa)[ok]; dm -= dm.mean(); dw = (wh["F"] - Fa)[ok]; dw -= dw.mean()
acc = np.array(st["acceptance"])
res = dict(chi2=chi2, zmax=zmax, thr=n + 6 * np.sqrt(2 * n), mbar_max_dF=float(np.abs(dm).max()), wham_max_dF=float(np.abs(dw).max()),
           acc_median=float(np.median(acc[acc >= 0])), acc_min=float(acc[acc >= 0].min()), round_trips_min=int(min(st["stats"]["round_trips"])),
           overlap_min=float(min(mb["overlap"][k, k + 1] for k in range(n - 1))), nblocks=int(S["cv"].shape[1]))
res["pass"] = bool(chi2 < res["thr"] and res["mbar_max_dF"] < 0.35 and res["acc_median"] >= 0.2 and res["acc_min"] >= 0.05 and res["round_trips_min"] >= 2 and res["overlap_min"] >= 0.03)
print(json.dumps(res))
if a.json: json.dump(res, open(a.json, "w"))
sys.exit(0 if res["pass"] else 1)
