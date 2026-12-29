#!/usr/bin/env python3
"""
Analysis of an RNA rung (L2/L3): PMF in r, MBAR-weighted populations of a structure-defined bound state, standard-state association free energy with the
threshold variants of gate E6, block-bootstrap interval, for one or several sets. numpy/scipy only.

    analyze_rung.py RUN_DIR:label [RUN_DIR:label ...] --state "kiss>=4,stem>=8" --variants "kiss>=3,stem>=7;kiss>=5,stem>=9" --box-L 80 --bins 0.7 17 34 [--boot 20] [--unimolecular] --out rung.json
The restrained distance is the column `cv`; monitors are the other columns of series_rank*.dat. The first burn-in blocks are found per set by the Chodera rule
(common to the windows, as in analyze_umbrex.py).
"""
import argparse, json, math, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umbrex_core import Windows, read_series
from umbrex_analysis import (folding_from_states, mbar_solve, mbar_weights, reduced_bias, integrated_autocorr_time, subsample_indices, binding_from_states, tail_flatness,
                             pmf_from_weights, block_bootstrap_series)
from analyze_umbrex import detect_equilibration


def parse_state(text):
    conds = []
    for c in text.split(","):
        m = re.match(r"\s*(\w+)\s*(>=|<=|>|<)\s*([-\d.]+)\s*$", c)
        if not m:
            raise ValueError("cannot parse state condition %r" % c)
        conds.append((m.group(1), m.group(2), float(m.group(3))))
    return conds


def state_mask(cols, conds):
    ok = np.ones(len(next(iter(cols.values()))), dtype=bool)
    for name, op, val in conds:
        x = cols[name]
        ok &= {">=": x >= val, "<=": x <= val, ">": x > val, "<": x < val}[op]
    return ok


def window_columns(S, names, n):
    """Per window time series (ordered by block) of cv and the monitors: dict name -> array (n, nblocks)."""
    nb = S["cv"].shape[1]
    out = {k: np.full((n, nb), np.nan) for k in names}
    for r in range(n):
        w = S["window"][r]
        for k in names:
            out[k][w, np.arange(nb)] = S[k][r]
    return out


def analyze_set(run, edges, conds_main, variants, box_L, n_boot, seed=0, r_tail=3.0, unimolecular=False):
    st = json.load(open(os.path.join(run, "stats.json")))
    W = Windows.from_dict(st["windows"]); n = len(W)
    S = read_series(run, n)
    names = [k for k in S if k not in ("block", "window", "phase")]
    cols = window_columns(S, names, n)
    phase = S["phase"][0]
    first = int(np.where(phase == 1)[0][0]) if np.any(phase == 1) else 0
    t0 = [detect_equilibration(cols["cv"][w, first:]) for w in range(n)]
    burn = first + int(max(t0))
    res = {"n_blocks": int(S["cv"].shape[1]), "burn_in_block_index": burn, "t0_per_window": [int(t) for t in t0]}

    def pooled(rng=None, from_idx=burn, to_idx=None):
        rr, kk, ex = [], [], {k: [] for k in names if k != "cv"}
        for w in range(n):
            x = cols["cv"][w, from_idx:to_idx]
            sel = np.arange(x.size)
            if rng is not None:
                # block bootstrap of the time order inside the window: resample blocks of 4 tau_int, keep the monitors together with the cv
                tau = max(integrated_autocorr_time(x), 1.0)
                bl = max(int(math.ceil(4 * tau)), 1)
                nb = int(math.ceil(x.size / bl))
                starts = rng.integers(0, max(x.size - bl + 1, 1), nb)
                sel = np.concatenate([np.arange(s0, min(s0 + bl, x.size)) for s0 in starts])[:x.size]
            xs = x[sel]
            thin = subsample_indices(xs)
            rr.append(xs[thin]); kk.append(np.full(thin.size, w))
            for k in ex:
                ex[k].append(cols[k][w, from_idx:to_idx][sel][thin])
        return np.concatenate(rr), np.concatenate(kk), {k: np.concatenate(v) for k, v in ex.items()}

    dcols = sorted([k for k in names if re.fullmatch(r"d\d+", k)], key=lambda x: int(x[1:]))

    def solve(r, kk, ex):
        Nk = np.bincount(kk, minlength=n).astype(float)
        if dcols:   # joint restraint of several distances: u_kn = beta sum_i k_k (d_i - c_k)^2 / 2 from the logged distances
            D = np.stack([ex[c] for c in dcols], axis=1)
            u = W.beta * 0.5 * W.stiffs[:, None] * np.sum((D[None, :, :] - W.centers[:, None, None]) ** 2, axis=2)
        else:
            u = reduced_bias(W, r)
        f, ld, _ = mbar_solve(u, Nk)
        return mbar_weights(ld), f, Nk

    def evaluate(r, kk, ex):
        w, f, Nk = solve(r, kk, ex)
        out = {}
        out["pmf"] = None
        p, _ = np.histogram(r, bins=edges, weights=w)
        with np.errstate(divide="ignore"):
            F = -np.log(p); F -= F[np.isfinite(F)].min()
        out["pmf"] = F
        rmax = float(W.centers[-1])
        res_states = {}
        for label, conds in [("main", conds_main)] + [("variant%d" % i, c) for i, c in enumerate(variants)]:
            bound = state_mask(ex, conds)
            res_states[label] = folding_from_states(w, bound) if unimolecular else binding_from_states(r, w, bound, box_L, rmax, r_tail)
        out["states"] = res_states
        out["tail_flatness"] = tail_flatness(r, w[:], rmax, r_tail)
        return out

    r, kk, ex = pooled()
    full = evaluate(r, kk, ex)
    h = (cols["cv"].shape[1] - burn) // 2
    half1 = evaluate(*pooled(from_idx=burn, to_idx=burn + h))
    half2 = evaluate(*pooled(from_idx=burn + h, to_idx=None))
    res["N_k_thinned"] = np.bincount(kk, minlength=n).tolist()
    res["pmf_centres"] = (0.5 * (edges[1:] + edges[:-1])).tolist()
    res["pmf"] = full["pmf"].tolist()
    res["tail_flatness"] = full["tail_flatness"]
    res["states"] = full["states"]
    res["half1"] = {k: v.get("dG_std") for k, v in half1["states"].items()}
    res["half2"] = {k: v.get("dG_std") for k, v in half2["states"].items()}
    # bootstrap
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in full["states"]}
    for _ in range(n_boot):
        try:
            b = evaluate(*pooled(rng=rng))
        except Exception:
            continue
        for k, v in b["states"].items():
            boots[k].append(v["dG_std"])
    res["bootstrap_dG_std"] = {k: ([float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if len(v) > 5 and np.all(np.isfinite(v)) else None) for k, v in boots.items()}
    # tracking and acceptance
    mean_cv = [float(np.nanmean(cols["cv"][w, burn:])) for w in range(n)]
    res["window_mean_cv"] = mean_cv
    res["tracking_dev"] = [abs(m - c) for m, c in zip(mean_cv, W.centers)]
    res["acceptance"] = st["acceptance"]
    res["round_trips_window_space"] = st["stats"]["round_trips"]
    # monitors per window (means)
    res["monitor_means"] = {k: [float(np.nanmean(cols[k][w, burn:])) for w in range(n)] for k in names if k != "cv"}
    res["windows"] = {"centers": W.centers.tolist(), "stiffs": W.stiffs.tolist()}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--state", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--box-L", type=float, required=True)
    ap.add_argument("--bins", nargs=3, type=float, required=True)
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--unimolecular", action="store_true", help="folding of one molecule (hairpin): dG = -ln(P_folded/P_unfolded), no standard-state term")
    ap.add_argument("--out", default="rung.json")
    a = ap.parse_args()
    edges = np.linspace(a.bins[0], a.bins[1], int(a.bins[2]) + 1)
    variants = [parse_state(v) for v in a.variants.split(";") if v.strip()]
    out = {}
    for spec in a.runs:
        path, _, label = spec.partition(":")
        out[label or path] = analyze_set(path, edges, parse_state(a.state), variants, a.box_L, a.boot, unimolecular=a.unimolecular)
        r = out[label or path]
        s = r["states"]["main"]
        print("%s: burn-in index %d, dG_box %.2f dG_std %.2f kT, P_bound(sampled) %.3f, bootstrap 95%% %s, halves dG_std %s / %s, variants %s" % (
            label or path, r["burn_in_block_index"], s["dG_box"], s["dG_std"], s.get("bound_fraction_in_sampled_range", 0.0), r["bootstrap_dG_std"]["main"], r["half1"]["main"], r["half2"]["main"],
            ["%.2f" % r["states"][k]["dG_std"] for k in r["states"] if k != "main"]))
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
