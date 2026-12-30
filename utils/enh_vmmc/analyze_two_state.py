#!/usr/bin/env python3
"""Two-state analysis (duplex association or hairpin folding) of chunked VMMC umbrella runs, gates E1-E6.

usage: analyze_two_state.py --system duplex|hairpin --nop 1 --runs 'glob' [--runs ...] --T 72 --c-box 3.3585e-4 \
          --thresholds 1,2,3 --primary 1 --out result.json
One call = one (system, temperature) set.  All runs matching the globs must have the same state space and
weights semantics.  Quantities (all from the post-burn-in series, WHAM):
   duplex : r(nb) = P(n >= nb) / P(n < nb)  ,  K = r / c_box  (1/M),  dG = -RT ln K  (kcal/mol, standard state 1 M)
   hairpin: K = P(n >= nf) / P(n < nf), dG = -RT ln K
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vmmc_tools as vt
import vmmc_analysis as va

R_KCAL = 1.98720425864083e-3


def ratio(p, nb, ns):
    pb = p[nb:ns].sum()
    pu = p[:nb].sum()
    return pb / pu


def analyse(rundirs, nop, T_c, thresholds, primary, c_box=None, nboot=200, seed=1):
    kT = R_KCAL * (T_c + 273.15)
    rs, info = va.prepare(rundirs, nop)
    S = rs.S
    # states are 0..S-1 in order of first appearance: remap to the integer value of the (single) OP
    order = np.argsort([s[0] for s in rs.space.states])
    vals = np.array([s[0] for s in rs.space.states])
    out = dict(T_c=T_c, n_runs=len(rs.runs), runs=info)
    # relabel so that index = OP value (needs all values 0..max present)
    nmax = int(vals.max())
    remap = {i: int(vals[i]) for i in range(S)}
    for r in rs.runs:
        r["ids"] = np.array([remap[i] for i in r["ids"]])
    space = vt.StateSpace([(v,) for v in range(nmax + 1)])
    for r in rs.runs:
        r["wvec"] = np.array([r["wd"].get((v,), 0.0) for v in range(nmax + 1)])
    rs = vt.RunSet(space, rs.runs)
    ns = rs.S
    tau = np.array([r["tau"] for r in rs.runs])
    blocks = [max(int(math.ceil(2 * t)), 1) for t in tau]
    out["tau_int_samples"] = tau.tolist()
    out["run_len_samples"] = [len(r["ids"]) for r in rs.runs]
    out["run_len_over_tau"] = [len(r["ids"]) / t for r, t in zip(rs.runs, tau)]

    p = rs.p()
    out["p"] = p.tolist()
    out["F_kT"] = va.free_energy_profile(p).tolist()

    def dG_vec(pp):
        v = []
        for nb in thresholds:
            r = ratio(pp, nb, ns)
            v.append(math.log(r) if r > 0 else float("nan"))
        return np.array(v)

    lnr = dG_vec(p)
    boots = rs.bootstrap(nboot, blocks, seed=seed, fun=dG_vec)
    res = {}
    for i, nb in enumerate(thresholds):
        b = boots[:, i]
        b = b[np.isfinite(b)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        d = dict(ln_ratio=float(lnr[i]), ln_ratio_ci95=[float(lo), float(hi)], ci_width_kT=float(hi - lo))
        if c_box:
            d["ln_K"] = float(lnr[i] - math.log(c_box))
            d["dG_kcal"] = float(-kT * (lnr[i] - math.log(c_box)))
            d["K_per_M"] = float(math.exp(d["ln_K"]))
        else:
            d["dG_kcal"] = float(-kT * lnr[i])
        res[str(nb)] = d
    out["thresholds"] = res
    out["primary"] = primary
    out["kT_kcal"] = kT

    # E1 two-sided
    sides, idx = va.side_split(rs)
    e1 = dict(sides=sides, runs_per_side={sd: len(idx[sd]) for sd in sides})
    if len(sides) >= 2:
        pa = va.sub_runset(rs, idx[sides[0]]).p()
        pb = va.sub_runset(rs, idx[sides[1]]).p()
        e1["ks"] = vt.weighted_ks(pa, pb, np.arange(ns))
        mean_a = float((pa * np.arange(ns)).sum() / pa.sum())
        mean_b = float((pb * np.arange(ns)).sum() / pb.sum())

        def mean_fun(pp):
            return np.array([(pp * np.arange(ns)).sum() / pp.sum()])

        sem = []
        for sd in sides[:2]:
            sub = va.sub_runset(rs, idx[sd])
            bl = [blocks[i] for i in idx[sd]]
            bb = sub.bootstrap(100, bl, seed=seed + 1, fun=mean_fun)
            sem.append(float(bb.std()))
        e1.update(mean_A=mean_a, mean_B=mean_b, sem_A=sem[0], sem_B=sem[1],
                  z=abs(mean_a - mean_b) / max(math.hypot(*sem), 1e-12))
        e1["pass"] = bool(e1["ks"] <= 0.2 and e1["z"] <= 2.0 and min(e1["runs_per_side"].values()) >= 2)
        e1["p_A"] = pa.tolist(); e1["p_B"] = pb.tolist()
    else:
        e1["pass"] = False
        e1["note"] = "only one side present"
    out["E1"] = e1

    # E2 drift between halves
    h0, h1 = va.half_runset(rs, 0), va.half_runset(rs, 1)
    ph0, ph1 = h0.p(), h1.p()
    bound = lambda pp: np.array([pp[primary:].sum() / pp.sum()])
    f0, f1 = float(bound(ph0)[0]), float(bound(ph1)[0])
    bb0 = h0.bootstrap(100, blocks, seed=seed + 2, fun=bound).std()
    bb1 = h1.bootstrap(100, blocks, seed=seed + 3, fun=bound).std()
    sdiff = math.hypot(bb0, bb1)
    out["E2"] = dict(bound_frac_half1=f0, bound_frac_half2=f1, sem_diff=float(sdiff),
                     z=float(abs(f1 - f0) / max(sdiff, 1e-12)), burn_in_samples=[r["t0"] for r in rs.runs])
    out["E2"]["pass"] = bool(out["E2"]["z"] <= 2.0)
    out["E2"]["pass_plan_1sem"] = bool(out["E2"]["z"] <= 1.0)

    # E3 ESS per state and run length
    ess = va.ess_thinned(rs)
    out["E3"] = dict(ess_per_state=ess.tolist(), min_ess=float(ess.min()),
                     min_run_len_over_tau=float(min(out["run_len_over_tau"])))
    ess_bound = float(ess[primary:].sum())
    ess_unb = float(ess[:primary].sum())
    out["E3"]["ess_bound"] = ess_bound
    out["E3"]["ess_unbound"] = ess_unb
    out["E3"]["pass"] = bool(ess_bound >= 50 and ess_unb >= 50 and min(out["run_len_over_tau"]) >= 20)

    # E4 CI width and plateau (primary threshold)
    ip = thresholds.index(primary)
    sems = []
    for mult in (4, 8, 16):
        bl = [max(int(math.ceil(mult * t)), 1) for t in tau]
        bb = rs.bootstrap(60, bl, seed=seed + 5, fun=lambda pp: np.array([math.log(ratio(pp, primary, ns))]))
        sems.append(float(bb.std()))
    out["E4"] = dict(ci_width_kT=res[str(primary)]["ci_width_kT"], sem_by_block_4_8_16_tau=sems,
                     plateau_ratio=float(max(sems) / max(min(sems), 1e-12)))
    out["E4"]["pass"] = bool(out["E4"]["ci_width_kT"] <= 2.0 and out["E4"]["plateau_ratio"] <= 1.3)

    # E5 halves and seed groups on profile, WHAM vs MBAR
    def prof(pp):
        return va.free_energy_profile(pp)
    ok_bins = ess >= 30
    d_half = np.abs(prof(ph0) - prof(ph1))
    e5 = dict(max_dF_halves_kT=float(np.nanmax(np.where(ok_bins, d_half, np.nan))) if ok_bins.any() else float("nan"))
    seeds = sorted(set(r["seed"] for r in rs.runs))
    groups = [[i for i, r in enumerate(rs.runs) if r["seed"] == sd] for sd in seeds]
    prof_g = []
    for g in groups:
        pg = va.sub_runset(rs, g).p()
        prof_g.append(prof(pg))
    dmax = 0.0
    for a in range(len(prof_g)):
        for b in range(a + 1, len(prof_g)):
            d = np.abs(prof_g[a] - prof_g[b])
            if ok_bins.any():
                dmax = max(dmax, float(np.nanmax(np.where(ok_bins, d, np.nan))))
    e5["max_dF_seed_groups_kT"] = dmax
    # MBAR on thinned samples
    ss, sr = [], []
    for ri, r in enumerate(rs.runs):
        step = max(int(math.ceil(2 * r["tau"])), 1)
        a = r["ids"][::step]
        ss.append(a); sr.append(np.full(len(a), ri))
    pm = vt.mbar_discrete(np.concatenate(ss), np.concatenate(sr), rs.wmat())
    pw_thin = vt.RunSet(rs.space, [dict(r, ids=r["ids"][::max(int(math.ceil(2 * r["tau"])), 1)]) for r in rs.runs]).p()
    e5["dlnr_wham_vs_mbar_kT"] = float(abs(math.log(ratio(pm, primary, ns)) - math.log(ratio(pw_thin, primary, ns))))
    e5["dlnr_mbar_vs_fullWHAM_kT"] = float(abs(math.log(ratio(pm, primary, ns)) - lnr[ip]))
    e5["overlap"] = "N/A (single flat-weight window)"
    e5["pass"] = bool(e5["max_dF_halves_kT"] <= 2.0 and e5["max_dF_seed_groups_kT"] <= 2.0 and e5["dlnr_wham_vs_mbar_kT"] <= 0.5)
    out["E5"] = e5

    # E6 threshold robustness
    vals_dG = [res[str(nb)]["ln_ratio"] for nb in thresholds]
    out["E6"] = dict(thresholds=thresholds, ln_ratio=vals_dG, spread_kT=float(max(vals_dG) - min(vals_dG)))
    out["E6"]["pass"] = bool(out["E6"]["spread_kT"] <= 2.0)

    # C++ histogram vs series estimate (engine consistency, descriptive)
    try:
        cpp = np.zeros(ns)
        for rd in rundirs:
            for d in sorted(glob.glob(os.path.join(rd, "c[0-9][0-9][0-9]"))):
                if os.path.exists(os.path.join(d, "done")):
                    _, st, cn, rd_, _ = vt.read_hist(os.path.join(d, "last_hist.dat"), nop)
                    for s, v in zip(st, rd_):
                        if s[0] < ns:
                            cpp[s[0]] += v
        pc = cpp / cpp.sum()
        out["cpp_hist"] = dict(p=pc.tolist(), ln_ratio_primary=float(math.log(ratio(pc, primary, ns))),
                               note="includes burn-in (only equilibration_steps of chunk 0 excluded)")
    except Exception as ex:  # pragma: no cover
        out["cpp_hist"] = dict(error=str(ex))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nop", type=int, default=1)
    ap.add_argument("--runs", action="append", required=True)
    ap.add_argument("--T", type=float, required=True, help="degrees C")
    ap.add_argument("--c-box", type=float, default=None)
    ap.add_argument("--thresholds", default="1,2,3")
    ap.add_argument("--primary", type=int, default=1)
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = []
    for g in a.runs:
        dirs += sorted(glob.glob(g))
    th = [int(x) for x in a.thresholds.split(",")]
    res = analyse(dirs, a.nop, a.T, th, a.primary, a.c_box, a.nboot)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
