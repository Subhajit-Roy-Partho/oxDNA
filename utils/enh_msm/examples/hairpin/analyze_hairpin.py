#!/usr/bin/env python3
"""Analysis of the hairpin campaign exactly as pre-registered in PROTOCOL_msm.md (sections 5-7).

  analyze_hairpin.py --base prod340 --direct direct_T340 --out out.json [--arms a,b] [--history]

Reads <base>/<arm>/state.pkl (arms) and the direct runs (obs.dat + trajectory.dat of every segment).
All numbers are recomputed from the raw files; nothing is tuned here.
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import enh_msm as E  # noqa: E402
from enh_msm.oxdna_io import iter_frames, kabsch_rmsd, read_columns, read_frame  # noqa: E402

KT = 340.0 / 3000.0
DT = 2500                      # steps per frame
LAGS = [2, 4, 8, 16, 32]
VARIANTS = {"primary": (4.5, 1.5), "loose": (3.5, 2.5), "strict": (5.5, 0.5)}
N_BOOT = 100


def sets_for(disc, fthr, uthr):
    c = disc.centers_ * disc.scale_
    return np.where(c[:, 0] >= fthr)[0], np.where(c[:, 0] <= uthr)[0]


def msm_quantities(msm, F, U):
    """dG_FU (kT), MFPT U->F and F->U in steps (hitting times, stationary weighted in the source set)."""
    idx = {s: i for i, s in enumerate(msm.active_set)}
    f = [idx[s] for s in F if s in idx]
    u = [idx[s] for s in U if s in idx]
    if not f or not u:
        return None
    pi = msm.pi
    dg = -np.log(pi[f].sum() / pi[u].sum())
    out = dict(dG=float(dg))
    for name, a, b in (("mfpt_UF", u, f), ("mfpt_FU", f, u)):
        try:
            r = E.tpt_rates(msm.transition_matrix, pi, a, b, msm.lag_time)
            out[name] = float(r["mfpt_hit"])
        except Exception:
            out[name] = float("nan")
    return out


def boot_ci(dtrajs, lag, F, U, n_states, n_boot=N_BOOT, seed=0):
    vals = []
    for s in E.bootstrap_trajectories(dtrajs, n_boot, seed):
        m = E.MSM.estimate(s, lag, DT, True, True, n_states)
        q = msm_quantities(m, F, U)
        if q:
            vals.append(q)
    out = {}
    for k in ("dG", "mfpt_UF", "mfpt_FU"):
        v = np.array([q[k] for q in vals if np.isfinite(q[k])])
        out[k] = dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), n=len(v)) if len(v) > 5 else None
    return out


def analyse_arm(results, n_clusters=100, seed=0, lags=LAGS, ck_boot=60):
    feats = [r.features for r in results]
    disc = E.KMeansDiscretizer(n_clusters, seed=seed).fit(feats)
    d = disc.assign(feats)
    n = disc.n_states
    res = dict(n_runs=len(results), n_frames=int(sum(len(x) for x in feats)), n_states=n)
    its = E.implied_timescales(d, lags, k=3, n_boot=N_BOOT, dt=DT, seed=seed)
    res["its"] = dict(lags=lags, its=its["its"].tolist(), se=its["se"].tolist(), active_fraction=its["active_fraction"].tolist())
    F, U = sets_for(disc, *VARIANTS["primary"])
    per_lag = {}
    for lag in lags:
        m = E.MSM.estimate(d, lag, DT, True, True, n)
        meta = E.metastable_sets(m, 2)
        flat = [E.its_flatness(its, i, lag_min=lag) for i in (0, 1)]
        ck_meta = E.chapman_kolmogorov(d, lag, meta, 4, ck_boot, DT, seed)
        ck_fu = E.chapman_kolmogorov(d, lag, [F, U], 4, ck_boot, DT, seed) if len(F) and len(U) else None
        per_lag[lag] = dict(M1=bool(all(f["flat"] for f in flat)), flat=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in f.items() if k != "lags"} for f in flat],
                            M2_meta=ck_meta["passed"], M2_fu=(ck_fu["passed"] if ck_fu else None),
                            ck_maxdiff=float(np.abs(ck_meta["diff"]).max()), active_fraction=m.active_fraction())
    res["per_lag"] = per_lag
    ok = [l for l in lags if per_lag[l]["M1"] and per_lag[l]["M2_meta"] and per_lag[l]["M2_fu"]]
    lag = ok[0] if ok else None
    res["analysis_lag"] = lag
    use = lag if lag is not None else 8
    res["lag_used_for_numbers"] = use
    res["lag_rule_satisfied"] = lag is not None
    m = E.MSM.estimate(d, use, DT, True, True, n)
    res["stuck"] = {"ok": None}
    rep = E.stuck_report(d, use, [F, U], DT)
    res["stuck"] = dict(ok=rep.ok, codes=rep.codes(), stats={k: v for k, v in rep.stats.items()})
    res["variants"] = {}
    for name, (ft, ut) in VARIANTS.items():
        Fv, Uv = sets_for(disc, ft, ut)
        q = msm_quantities(m, Fv, Uv) if len(Fv) and len(Uv) else None
        res["variants"][name] = dict(q=q, n_F=int(len(Fv)), n_U=int(len(Uv)),
                                     ci=boot_ci(d, use, Fv, Uv, n) if q else None)
    res["timescales"] = [float(x) for x in m.timescales(3)]
    res["active_fraction"] = m.active_fraction()
    res["counts_min_median"] = [int(E.state_counts(d, n).min()), float(np.median(E.state_counts(d, n)))]
    return res, disc


def load_direct(direct_dir, native_pos):
    runs = {}
    for rd in sorted(glob.glob(f"{direct_dir}/*/")):
        name = Path(rd).name
        feats = []
        for seg in sorted(glob.glob(f"{rd}/seg*/"), key=lambda p: int(Path(p.rstrip("/")).name[3:])):
            if not Path(seg, "done").exists():
                continue
            o = read_columns(Path(seg) / "obs.dat", 4)[1:]
            rm = np.array([kabsch_rmsd(f.pos, native_pos) for _, f in iter_frames(Path(seg) / "trajectory.dat", 18)])
            assert len(rm) == len(o), (seg, len(rm), len(o))
            feats.append(np.column_stack([o[:, 1], o[:, 2], rm]))
        if feats:
            runs[name] = np.concatenate(feats)
    return runs


def block_bootstrap_dg(label_runs, F, U, block=100, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    blocks = []
    for lab in label_runs.values():
        nb = len(lab) // block
        for b in range(nb):
            seg = lab[b * block:(b + 1) * block]
            blocks.append((np.isin(seg, F).sum(), np.isin(seg, U).sum()))
    blocks = np.array(blocks)
    tot = blocks.sum(axis=0)
    dg = -np.log(tot[0] / tot[1]) if tot[0] > 0 and tot[1] > 0 else np.nan
    bs = []
    for _ in range(n_boot):
        s = blocks[rng.integers(0, len(blocks), len(blocks))].sum(axis=0)
        if s[0] > 0 and s[1] > 0:
            bs.append(-np.log(s[0] / s[1]))
    return float(dg), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) > 5 else None, len(blocks)


def direct_kinetics(runs):
    """Hysteresis first-passage times (frame-level F: hb >= 5, U: hb <= 1) in steps (10^4 steps per frame)."""
    tF, tU = [], []     # time from first entry into F to next first entry into U, and vice versa
    n_ev = {}
    step = 10000
    for name, f in runs.items():
        hb = f[:, 0]
        state, t_enter, ev = None, 0, 0
        for i, h in enumerate(hb):
            s = "F" if h >= 5 else ("U" if h <= 1 else None)
            if s is None or s == state:
                continue
            if state is not None:
                (tF if state == "F" else tU).append((i - t_enter) * step)
                ev += 1
            state, t_enter = s, i
        n_ev[name] = ev
    return dict(F_to_U_mean=(float(np.mean(tF)) if tF else None), n_F_to_U=len(tF),
                U_to_F_mean=(float(np.mean(tU)) if tU else None), n_U_to_F=len(tU), events_per_run=n_ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--direct", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="least_counts,uniform_states,population,initial")
    ap.add_argument("--no-direct", action="store_true")
    a = ap.parse_args()
    native = read_frame(Path(a.base) / "native.conf", 18, 0).pos
    out = dict(arms={}, direct={})
    runs = {} if a.no_direct else load_direct(a.direct, native)
    if runs:
        out["direct"]["runs"] = {k: dict(frames=len(v), mean_hb=float(v[:, 0].mean())) for k, v in runs.items()}
        out["direct"]["kinetics"] = direct_kinetics(runs)
        fr = {k: v for k, v in runs.items() if k.startswith("F")}
        un = {k: v for k, v in runs.items() if k.startswith("U")}
        for nm, grp in (("all", runs), ("folded_start", fr), ("unfolded_start", un)):
            if grp:
                allv = np.concatenate(list(grp.values()))
                out["direct"][f"hb_frame_level_{nm}"] = dict(P_hb_ge5=float((allv[:, 0] >= 5).mean()), P_hb_le1=float((allv[:, 0] <= 1).mean()))
    for arm in a.arms.split(","):
        sp = Path(a.base) / arm / "state.pkl"
        if not sp.exists():
            continue
        s = pickle.load(open(sp, "rb"))
        res, disc = analyse_arm(s["results"])
        res["history"] = s["history"][-1] if s["history"] else None
        res["total_steps"] = s["steps"]
        res["wall_sum_s"] = s["wall"]
        if runs:
            lab = {k: disc.assign(v) for k, v in runs.items()}
            res["direct_on_arm_clusters"] = {}
            for vn, (ft, ut) in VARIANTS.items():
                F, U = sets_for(disc, ft, ut)
                if not len(F) or not len(U):
                    continue
                d_all = block_bootstrap_dg(lab, F, U)
                d_f = block_bootstrap_dg({k: v for k, v in lab.items() if k.startswith("F")}, F, U)
                d_u = block_bootstrap_dg({k: v for k, v in lab.items() if k.startswith("U")}, F, U)
                res["direct_on_arm_clusters"][vn] = dict(all=d_all, folded_start=d_f, unfolded_start=d_u)
        out["arms"][arm] = res
        print(arm, "analysis lag", res["analysis_lag"], "n_states", res["n_states"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
