"""Build the gate-results dict of one umbrella / window-exchange set from raw logs and evaluate E1-E9.

Typical use (see replay.py for the R1 data and tests/test_toy_exchange.py for synthetic ones):

    cell = UmbrellaCell(sets=[UmbrellaSet('a1', 'folded', 11, log_a1), ...], bias_u=u, edges=edges,
                        q_fold=..., q_fold_from_structure=True, lo=..., hi=...)
    out = assess_cell(cell)
    out['sets']['a1']['verdict']     # evaluate_gates() output
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import exchange as ex
from . import freeenergy as fe
from . import timeseries as ts
from .gates import evaluate_gates


@dataclass
class UmbrellaSet:
    label: str
    side: str                       # 'folded' | 'unfolded' (or any two labels)
    seed: int | None
    log: ex.ExchangeLog


@dataclass
class UmbrellaCell:
    sets: list
    bias_u: Callable                # u(k, x): reduced bias energy of window k at coordinates x
    edges: np.ndarray               # bin edges of the coordinate
    q_fold: float
    q_fold_from_structure: bool
    lo: float                       # structure-defined 'unfolded' boundary for round trips
    hi: float                       # structure-defined 'folded' boundary for round trips
    dg_offsets: tuple = (-2, 0, 2)
    committor: dict | None = None
    bic: dict | None = None
    controls: dict | None = None
    used_bin_mass: float = 1e-3
    bin_ess_min_for_profiles: float = 30.0

    @property
    def centers(self):
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def n_bins(self):
        return len(self.edges) - 1

    def bin_index(self, x):
        return np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, self.n_bins - 1)

    def u_matrix(self, n_windows):
        return np.array([self.bias_u(k, self.centers) for k in range(n_windows)])


def _counts(idx, n_bins):
    return np.array([np.bincount(idx[:, k], minlength=n_bins)[:n_bins] for k in range(idx.shape[1])], dtype=float)


def _analyse_set(cell: UmbrellaCell, s: UmbrellaSet, n_boot, seed, burn=None):
    log = s.log
    nb, K = log.x.shape
    eq = [ts.detect_equilibration(log.x[:, w]) for w in range(K)]
    t0s = [e.t0 for e in eq]
    burn_used = int(max(t0s)) if burn is None else int(burn)
    X = log.x[burn_used:]
    idx = cell.bin_index(X)
    B = cell.n_bins
    u = cell.u_matrix(K)
    taus = [ts.tau_int(X[:, w]) for w in range(K)]
    counts = _counts(idx, B)
    w = fe.wham(counts, u)
    centers = cell.centers
    # thinned counts per bin (series thinned by ceil(2 tau) per window)
    thinned = np.zeros(B)
    for k in range(K):
        stride = ts.thin_stride(taus[k].tau)
        thinned += np.bincount(idx[::stride, k], minlength=B)[:B]
    used = w.p >= cell.used_bin_mass
    return dict(label=s.label, side=s.side, seed=s.seed, burn=burn_used, t0s=t0s, at_limit=[e.at_limit for e in eq], X=X, idx=idx, u=u, taus=taus,
                counts=counts, wham=w, thinned=thinned, used=used, K=K)


def assess_cell(cell: UmbrellaCell, n_boot=200, seed=0, thresholds=None):
    """Analyse every set of the cell and evaluate the gates for each set; E1 and the between-seed part of E5 are
    cell-level quantities attached to every set.  Returns dict(sets={label: {results, verdict, details}}, cell={...})."""
    an = [_analyse_set(cell, s, n_boot, seed) for s in cell.sets]
    K = an[0]["K"]
    q = cell.centers

    # ---- E1 (cell level): per window, folded-start vs unfolded-start groups
    sides = sorted({a["side"] for a in an})
    n_starts = {sd: sum(1 for a in an if a["side"] == sd) for sd in sides}
    e1_windows = []
    if len(sides) == 2:
        for k in range(K):
            ga = [a["X"][:, k] for a in an if a["side"] == sides[0]]
            gb = [a["X"][:, k] for a in an if a["side"] == sides[1]]
            t = ts.two_sided_test(ga, gb)
            e1_windows.append(dict(window=k, z=t["z"], ks=t["ks"], ks_noise95=t["ks_noise95"], rhat=t["rhat"], jsd=t["jsd"],
                                   mean_a=t["mean_a"], mean_b=t["mean_b"]))
    e1 = dict(n_starts=n_starts, seeds_recorded=all(a["seed"] is not None for a in an), windows=e1_windows)

    out_sets = {}
    for i, (s, a) in enumerate(zip(cell.sets, an)):
        X, idx, K = a["X"], a["idx"], a["K"]
        # E2
        drifts = [ts.drift_test(X[:, k]) for k in range(K)]
        e2 = dict(burn_in_method="chodera", burn=a["burn"], windows=[dict(window=k, drift_z=d["drift_z"], equilibrated=not a["at_limit"][k]) for k, d in enumerate(drifts)])
        # E3
        e3 = dict(windows=[dict(window=k, ess=t.ess, n_over_tau=t.n / t.tau, tau=t.tau, reliable=t.reliable, constant=t.constant)
                           for k, t in enumerate(a["taus"])],
                  bins=[dict(bin=int(b), center=float(q[b]), thinned_count=float(a["thinned"][b])) for b in np.nonzero(a["used"])[0]])
        # E4
        blocks = [ts.block_average(X[:, k]) for k in range(K)]
        bh, ess_limited = [], []
        for k in range(K):
            H, bl, lim = fe.block_histograms(idx[:, k], cell.n_bins, a["taus"][k].tau)
            bh.append(H)
            ess_limited.append(lim)
        qfs = [cell.q_fold + o for o in cell.dg_offsets]
        boot = fe.bayesian_bootstrap_dg(bh, a["u"], q, qfs, n_boot=n_boot, seed=seed + i, f0=a["wham"].f)
        ci = boot[float(cell.q_fold)]
        e4 = dict(plateau=[b.plateau for b in blocks],
                  dg_ci=[dict(q_fold=cell.q_fold, width=ci["width"], lo=ci["lo"], hi=ci["hi"], frac_undefined=ci["frac_undefined"])])
        # E5
        h = X.shape[0] // 2
        w1 = fe.wham(_counts(idx[:h], cell.n_bins), a["u"])
        w2 = fe.wham(_counts(idx[h:2 * h], cell.n_bins), a["u"])
        mask = a["thinned"] >= cell.bin_ess_min_for_profiles
        half_dF = fe.profile_max_difference(w1.p, w2.p, mask) if mask.sum() >= 2 else float("nan")
        seed_dF = None
        sib = [b for j, b in enumerate(an) if j != i and b["side"] == a["side"]]
        if sib:
            vals = []
            for b in sib:
                m = mask & (b["thinned"] >= cell.bin_ess_min_for_profiles)
                vals.append(fe.profile_max_difference(a["wham"].p, b["wham"].p, m) if m.sum() >= 2 else float("nan"))
            seed_dF = float(np.nanmax(vals)) if not all(math.isnan(v) for v in vals) else float("nan")
        mb, occ = fe.mbar_from_histograms(a["counts"], a["u"])
        pm = np.zeros(cell.n_bins)
        pm[occ] = mb.unbiased_weights()
        dg_w = fe.delta_g(a["wham"].p, q, cell.q_fold)
        dg_m = fe.delta_g(pm, q, cell.q_fold)
        diff = abs(dg_w - dg_m) if (dg_w is not None and dg_m is not None) else None
        ov = mb.overlap_matrix()
        nbr = [min(ov[k, k + 1], ov[k + 1, k]) for k in range(K - 1)]
        e5 = dict(half_dF_max=half_dF, wham_mbar_dG_diff=diff, overlap_min=float(min(nbr)) if nbr else float("nan"),
                  n_profile_bins=int(mask.sum()))
        if seed_dF is not None:
            e5["seed_dF_max"] = seed_dF
        # E6
        scan = fe.delta_g_scan(a["wham"].p, q, cell.q_fold, cell.dg_offsets)
        e6 = dict(scan=scan, q_fold_from_structure=cell.q_fold_from_structure)
        # E8
        sw = ex.swap_acceptance(s.log, a["burn"])
        rt = ex.round_trips_coordinate(s.log, cell.lo, cell.hi, a["burn"])
        rl_all = ex.round_trips_label(s.log, 0)
        rl_post = ex.round_trips_label(s.log, a["burn"])
        rule = ex.swap_rule_check(s.log, cell.bias_u, a["burn"])
        e8 = dict(method="exchange", swap=dict(median=sw["median"], min=sw["min"], per_pair=sw["per_pair"]),
                  round_trips=dict(min=rt["min"], median=rt["median"], per_replica=rt["per_replica"],
                                   replicas_visiting_both=rt["replicas_visiting_both"], max_coordinate=rt["max_coordinate"],
                                   label_space_all_blocks_total=rl_all["total"], label_space_post_burn_total=rl_post["total"],
                                   label_space_all_blocks_median=rl_all["median"], label_space_post_burn_median=rl_post["median"]),
                  rule_ok=rule["rule_ok"], rule_check=dict(observed=rule["observed"], predicted=rule["predicted"], z=rule["z"]))
        results = dict(e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e6=e6)
        if cell.committor is not None or cell.bic is not None:
            results["e7"] = dict(committor=cell.committor, bic=cell.bic)
        results["e8"] = e8
        if cell.controls is not None:
            results["e9"] = cell.controls
        verdict = evaluate_gates(results, thresholds)
        details = dict(burn=a["burn"], t0_per_window=a["t0s"], delta_g=dg_w, delta_g_mbar=dg_m, delta_g_scan=scan,
                       delta_g_bootstrap={str(k): v for k, v in boot.items()}, wham_converged=a["wham"].info.converged,
                       ess_limited_windows=[k for k, v in enumerate(ess_limited) if v],
                       block_plateau_windows=[b.plateau for b in blocks],
                       tau_per_window=[t.tau for t in a["taus"]], ess_per_window=[t.ess for t in a["taus"]],
                       p=a["wham"].p.tolist(), thinned_counts=a["thinned"].tolist())
        out_sets[s.label] = dict(results=results, verdict=verdict, details=details)

    dgs = {lab: v["details"]["delta_g"] for lab, v in out_sets.items()}
    defined = [x for x in dgs.values() if x is not None]
    spread = (max(defined) - min(defined)) if defined else None
    all_pass = all(v["verdict"]["summary"]["all_pass"] for v in out_sets.values())
    cell_ok = bool(all_pass and len(defined) == len(dgs) and spread is not None and spread <= 2.0)
    return dict(sets=out_sets, cell=dict(converged=cell_ok, all_sets_pass=all_pass, delta_g=dgs, delta_g_spread=spread))
