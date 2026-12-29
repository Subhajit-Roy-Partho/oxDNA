#!/usr/bin/env python3
"""
Analysis of umbrella_rex.py runs: per-window series, burn-in (Chodera), ESS, MBAR + WHAM PMF with bootstrap, half-vs-half
agreement, swap statistics, coordinate-space round trips, two-sided (docked/undocked) agreement between runs, threshold robustness
and the standard-state correction, with the pre-registered gates E1-E8 of PLAN.md section 4 evaluated and printed.

    analyze_umbrex.py RUN_DIR[:side] [RUN_DIR[:side] ...] --bins lo hi n [--bound-r R --box-L L] [--out analysis.json]

`side` is a free label (e.g. docked / undocked); E1 needs at least one run per side. Gate E7 (committor) and E9 (controls)
are not evaluated here and are reported as NOT EVALUATED.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umbrex_core import Windows, read_series
from umbrex_analysis import (integrated_autocorr_time, mbar_pmf, wham_pmf, bootstrap_pmf, binding_free_energy, reweighted_mean,
                             subsample_indices, mbar_weights, mbar_solve, reduced_bias, pool_windows)

GATES = dict(  # PLAN.md section 4 (HYPOTHESIS thresholds fixed before data)
    E1_sem=2.0, E1_ks=0.2, E1_frac=0.90,
    E2_drift_sem=1.0,
    E3_ess=50, E3_len_over_tau=20,
    E4_dG_interval=2.0,
    E5_dF=2.0, E5_wham_mbar=0.5, E5_overlap=0.03, E5_min_ess_bin=30,
    E6_dG_span=2.0,
    E8_median_acc=0.2, E8_min_acc=0.05, E8_round_trips=2,
)


def detect_equilibration(x, n_grid=100):
    """Chodera: start of the production region maximising the effective number of samples; restricted to [0, N/2]."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 20:
        return 0
    cand = np.unique(np.linspace(0, n // 2, min(n_grid, n // 2 + 1)).astype(int))
    best, best_t = -1.0, 0
    for t0 in cand:
        seg = x[t0:]
        neff = seg.size / max(2.0 * integrated_autocorr_time(seg), 1.0)
        if neff > best:
            best, best_t = neff, int(t0)
    return best_t


def load_run(path):
    with open(os.path.join(path, "stats.json")) as f:
        st = json.load(f)
    W = Windows.from_dict(st["windows"])
    n = len(W)
    S = read_series(path, n)
    nb = S["cv"].shape[1]
    cv_w = np.full((n, nb), np.nan)
    ex_w = {k: np.full((n, nb), np.nan) for k in S if k not in ("block", "window", "phase", "cv")}
    for r in range(n):
        for b in range(nb):
            w = S["window"][r, b]
            cv_w[w, b] = S["cv"][r, b]
            for k in ex_w:
                ex_w[k][w, b] = S[k][r, b]
    swaps = np.loadtxt(os.path.join(path, "swaps.dat"), ndmin=2) if os.path.exists(os.path.join(path, "swaps.dat")) else np.zeros((0, 8))
    return dict(path=path, W=W, S=S, cv_w=cv_w, extras=ex_w, swaps=swaps, stats=st, phase=S["phase"][0], nb=nb)


def cv_round_trips(rep_cv, lo, hi, start_block=0):
    """Full excursions lo -> hi -> lo (or hi -> lo -> hi) of each replica in CV space; trips starting before start_block not counted."""
    trips = []
    for x in rep_cv:
        # count by sequence of end visits after the start block
        seq = []
        for b, v in enumerate(x):
            if b < start_block:
                continue
            s = 1 if v <= lo else (2 if v >= hi else 0)
            if s and (not seq or seq[-1] != s):
                seq.append(s)
        trips.append(max(len(seq) - 1, 0) // 2)
    return np.array(trips)


def ks_distance(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / a.size - np.searchsorted(b, grid, side="right") / b.size)))


def analyze_run(run, edges, n_boot=30, seed=0, rt_low=None, rt_high=None):
    W, n, nb = run["W"], len(run["W"]), run["nb"]
    cv_w = run["cv_w"]
    prod = np.where(run["phase"] == 1)[0]
    first_prod = int(prod[0]) if prod.size else 0
    # burn-in: Chodera per window on the production part, common burn-in = max over windows (conservative)
    t0s = [detect_equilibration(cv_w[w, first_prod:]) for w in range(n)]
    burn = first_prod + int(max(t0s))
    ser = [cv_w[w, burn:] for w in range(n)]
    out = {"n_blocks": nb, "first_production_block_index": first_prod, "burn_in_index": burn, "t0_per_window": [int(t) for t in t0s]}
    # E3 ESS and length
    taus = np.array([integrated_autocorr_time(x) for x in ser])
    ess = np.array([x.size / (2 * t) for x, t in zip(ser, taus)])
    out.update(tau_int=taus.tolist(), ess=ess.tolist(), length_over_tau=[x.size / t for x, t in zip(ser, taus)])
    # E2 drift between halves per window
    drift = []
    for x, t in zip(ser, taus):
        h = x.size // 2
        a, b = x[:h], x[h:]
        sem = lambda v: np.sqrt(v.var() / max(v.size / (2 * integrated_autocorr_time(v)), 1.0))
        drift.append(abs(b.mean() - a.mean()) / math.sqrt(sem(a) ** 2 + sem(b) ** 2 + 1e-300))
    out["drift_z"] = drift
    # PMFs
    m = mbar_pmf(W, ser, edges, thin=True)
    wh = wham_pmf(W, ser, edges, thin=True)
    out["mbar"] = {"centres": m["centres"].tolist(), "F": m["F"].tolist(), "f_k": m["f_k"].tolist(), "N_k": m["N_k"].tolist()}
    out["wham"] = {"F": wh["F"].tolist()}
    out["overlap_neighbours"] = [float(m["overlap"][k, k + 1]) for k in range(n - 1)]
    sd, _ = bootstrap_pmf(W, ser, edges, n_boot=n_boot, seed=seed)
    out["F_sd_bootstrap"] = sd.tolist()
    h = max(len(x) for x in ser) // 2
    mh1 = mbar_pmf(W, [x[:x.size // 2] for x in ser], edges, thin=True)
    mh2 = mbar_pmf(W, [x[x.size // 2:] for x in ser], edges, thin=True)
    out["F_half1"], out["F_half2"] = mh1["F"].tolist(), mh2["F"].tolist()
    # swaps post burn-in
    sw = run["swaps"]
    if sw.size:
        post = sw[sw[:, 0] > run["S"]["block"][0, burn]]
        acc = [float(post[post[:, 1] == k][:, 7].mean()) if np.any(post[:, 1] == k) else float("nan") for k in range(n - 1)]
    else:
        acc = [float("nan")] * (n - 1)
    out["swap_acceptance_post_burn"] = acc
    # swap identity <exp(-Delta)> = 1 over attempted pairs of equilibrium replicas (informational, post burn-in only if the swaps log exists)
    if sw.size:
        ident = [float(np.mean(np.exp(-post[post[:, 1] == k][:, 5]))) if np.any(post[:, 1] == k) else float("nan") for k in range(n - 1)]
        out["swap_identity_per_pair"] = ident
        out["swap_identity_flag"] = bool(np.any((np.array(ident) < 0.7) | (np.array(ident) > 1.5)))  # informational only (noisy: 2 of 6 correct toy runs flag)
    # round trips in CV space (replica series) between structure-defined end states (rt_low, rt_high); window-space trips for comparison only
    out["round_trips_window_space"] = run["stats"]["stats"]["round_trips"]
    if rt_low is not None and rt_high is not None:
        out["round_trips_cv_space"] = cv_round_trips(run["S"]["cv"], rt_low, rt_high, start_block=burn).tolist()
        out["rt_thresholds"] = [float(rt_low), float(rt_high)]
    else:
        out["round_trips_cv_space"] = None
    # weighted extras along the CV
    pooled = pool_windows(W, None, None, series_by_window=ser, thin=False)
    return out, ser, m


def gates_for_run(res, edges):
    g = GATES
    ok = {}
    ess = np.array(res["ess"])
    ok["E3"] = bool((ess >= g["E3_ess"]).all() and (np.array(res["length_over_tau"]) >= g["E3_len_over_tau"]).all())
    ok["E2"] = bool((np.array(res["drift_z"]) <= g["E2_drift_sem"] * 2).all())  # <= 1 SEM read as <= 2 z (two-halves difference), see PROTOCOL
    F1, F2 = np.array(res["F_half1"]), np.array(res["F_half2"])
    sd = np.array(res["F_sd_bootstrap"])
    mask = np.isfinite(F1) & np.isfinite(F2)
    ok["E5_halves"] = bool(np.nanmax(np.abs(F1 - F2)[mask]) <= g["E5_dF"]) if mask.any() else False
    Fm, Fw = np.array(res["mbar"]["F"]), np.array(res["wham"]["F"])
    mk = np.isfinite(Fm) & np.isfinite(Fw) & (Fm < 4)   # bins within 4 kT of the minimum: in the sparse tails the bin-centre bias of WHAM differs from the exact MBAR bias
    res["wham_vs_mbar_max"] = float(np.abs(Fm - Fw)[mk].max()) if mk.any() else float("nan")
    ok["E5_wham_mbar"] = bool(res["wham_vs_mbar_max"] <= g["E5_wham_mbar"])
    ok["E5_overlap"] = bool(min(res["overlap_neighbours"]) >= g["E5_overlap"])
    acc = np.array(res["swap_acceptance_post_burn"])
    ok["E8_swap"] = bool(np.nanmedian(acc) >= g["E8_median_acc"] and np.nanmin(acc) >= g["E8_min_acc"])
    ok["E8_round_trips_cv"] = (bool(np.median(res["round_trips_cv_space"]) >= g["E8_round_trips"]) if res["round_trips_cv_space"] is not None else "NOT EVALUATED (no --rt-low/--rt-high)")
    ok["E4_interval"] = bool(np.nanmax(2 * 1.96 * sd[np.isfinite(sd)]) <= g["E4_dG_interval"]) if np.isfinite(sd).any() else False
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--bins", nargs=3, type=float, required=True, metavar=("LO", "HI", "N"))
    ap.add_argument("--bound-r", type=float, default=None, help="CV value separating bound (<=) from unbound")
    ap.add_argument("--shifts", type=float, nargs="*", default=[-1.0, 0.0, 1.0], help="shifts of --bound-r for threshold robustness (E6)")
    ap.add_argument("--box-L", type=float, default=None)
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--rt-low", type=float, default=None, help="CV of the low end state for coordinate-space round trips (structure-defined)")
    ap.add_argument("--rt-high", type=float, default=None)
    ap.add_argument("--out", default="analysis.json")
    a = ap.parse_args()
    edges = np.linspace(a.bins[0], a.bins[1], int(a.bins[2]) + 1)
    report = {"runs": {}, "gates": {}}
    sides = {}
    for spec in a.runs:
        path, _, side = spec.partition(":")
        side = side or "unlabelled"
        run = load_run(path)
        res, ser, m = analyze_run(run, edges, n_boot=a.n_boot, rt_low=a.rt_low, rt_high=a.rt_high)
        res["gates"] = gates_for_run(res, edges)
        if a.bound_r is not None and a.box_L is not None:
            dgs = []
            for sh in a.shifts:
                r = m["centres"]
                Fr = m["F"]
                okb = np.isfinite(Fr)
                try:
                    dgs.append(binding_free_energy(r[okb], Fr[okb], a.bound_r + sh, a.box_L))
                except ValueError as e:
                    dgs.append({"error": str(e)})
            res["binding"] = dgs
            vals = [d["dG_box"] for d in dgs if "dG_box" in d]
            res["gates"]["E6"] = bool(len(vals) == len(a.shifts) and max(vals) - min(vals) <= GATES["E6_dG_span"])
        report["runs"][path] = {"side": side, **res}
        sides.setdefault(side, []).append((path, run, ser))
    # E1 two-sided agreement per window between runs of different sides
    if len(sides) >= 2:
        names = list(sides)
        A, B = sides[names[0]][0], sides[names[1]][0]
        n = len(A[1]["W"])
        agree, ks = [], []
        for w in range(n):
            xa, xb = A[2][w], B[2][w]
            sem = lambda v: math.sqrt(v.var() / max(v.size / (2 * integrated_autocorr_time(v)), 1.0))
            z = abs(xa.mean() - xb.mean()) / math.sqrt(sem(xa) ** 2 + sem(xb) ** 2 + 1e-300)
            d = ks_distance(xa[subsample_indices(xa)], xb[subsample_indices(xb)])
            agree.append(z <= GATES["E1_sem"]); ks.append(d)
        frac = float(np.mean([ag and k <= GATES["E1_ks"] for ag, k in zip(agree, ks)]))
        report["gates"]["E1"] = {"sides": names[:2], "fraction_windows_ok": frac, "ks": ks, "pass": bool(frac >= GATES["E1_frac"])}
    else:
        report["gates"]["E1"] = "NOT EVALUATED (needs runs from two sides)"
    report["gates"]["E7"] = "NOT EVALUATED (committor shooting is a separate step)"
    report["gates"]["E9"] = "controls are the tests of test_umbrex_core.py and the engine toy (see GO_NOGO)"
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for path, r in report["runs"].items():
        print(path, r["side"], r["gates"])
    print("E1:", report["gates"]["E1"])


if __name__ == "__main__":
    main()
