"""Gate evaluator for the pre-registered equilibrium-confirmation gates E1-E9 (PLAN section 4, PROTOCOL_diag.md section 2).

`evaluate_gates(results)` is a pure function of a results dict of NUMBERS (built by `assess.assess_set` from raw data, or
by another lane).  It returns pass / fail / not-evaluated per gate with the numbers and the reasons.  Missing input is
"not evaluated" (pass = None) and counts as not passed in `all_pass`.

results schema (every key optional):
 e1: {n_starts: {side: int}, seeds_recorded: bool, windows: [{z, ks}, ...]}
 e2: {burn_in_method: 'chodera'|..., windows: [{drift_z, equilibrated}, ...]}
 e3: {windows: [{ess, n_over_tau}, ...], bins: [{bin, thinned_count}, ...]}   # bins = bins used for a free energy
 e4: {plateau: [bool, ...], dg_ci: [{q_fold, width}, ...]}
 e5: {half_dF_max, seed_dF_max, wham_mbar_dG_diff, overlap_min}                 # None/inf/nan = undefined
 e6: {scan: {range, all_defined}, q_fold_from_structure: bool}
 e7: {committor: {adequate, shots_ok}} and/or {bic: {adequate}}
 e8: {method: 'exchange', swap: {median, min}, round_trips: {per_replica | min, median}, rule_ok: bool}
     {method: 'ffs', n_flux_estimates, block_error_reported} | {method: 'msm', its_flat, ck_pass}
 e9: {known_answer_reproduced: bool, wrong_rule_detected: bool}
"""
from __future__ import annotations

import math

DEFAULT_THRESHOLDS = {
    "e1_min_starts_per_side": 2,
    "e1_z_max": 2.0,
    "e1_ks_max": 0.2,
    "e1_window_fraction": 0.90,
    "e2_drift_z_max": 1.0,
    "e2_window_fraction": 1.0,
    "e2_burn_in_method": "chodera",
    "e3_ess_min": 50.0,
    "e3_run_length_over_tau_min": 20.0,
    "e3_bin_count_min": 50.0,
    "e3_bin_fraction": 1.0,             # plan: every used bin
    "e4_plateau_fraction": 1.0,         # plan: every reported mean
    "e4_dg_ci_width_max": 2.0,
    "e5_dF_max": 2.0,
    "e5_wham_mbar_max": 0.5,
    "e5_overlap_min": 0.03,
    "e6_range_max": 2.0,
    "e8_swap_median_min": 0.2,
    "e8_swap_pair_min": 0.05,
    "e8_round_trips_min": 2,
    "e8_round_trips_rule": "all",       # 'all' = every replica (plan text), 'median' = R1 GC
}

# PROPOSAL (not applied by default; the plan-literal values above are the pre-registered ones): thresholds that keep the
# intent but account for the multiplicity of per-window / per-bin checks.  Measured false-reject rates of the literal
# values on stationary toy data are in PROTOCOL_diag.md (Amendments) and tests/test_calibration.py.
CALIBRATED_THRESHOLDS = {
    "e1_z_max": 3.0,
    "e2_drift_z_max": 3.0,
    "e3_bin_fraction": 0.8,
    "e4_plateau_fraction": 0.8,
}


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _gate(passed, numbers, reasons):
    return dict(passed=passed, numbers=numbers, reasons=reasons)


def _e1(r, th):
    if not r:
        return _gate(None, {}, ["no e1 input"])
    reasons = []
    ns = r.get("n_starts", {})
    need = th["e1_min_starts_per_side"]
    if len(ns) < 2 or any(v < need for v in ns.values()):
        reasons.append("fewer than %d independent starts on each side: %s" % (need, ns))
    if not r.get("seeds_recorded", False):
        reasons.append("seeds not recorded")
    w = r.get("windows", [])
    if not w:
        reasons.append("no per-window comparison")
        frac = 0.0
    else:
        good = [bool(_finite(x.get("z")) and x["z"] <= th["e1_z_max"] and _finite(x.get("ks")) and x["ks"] <= th["e1_ks_max"]) for x in w]
        frac = sum(good) / len(good)
        if frac < th["e1_window_fraction"]:
            reasons.append("windows with z <= %.1f and KS <= %.2f: %.2f < %.2f" % (th["e1_z_max"], th["e1_ks_max"], frac, th["e1_window_fraction"]))
    return _gate(not reasons, dict(n_starts=ns, window_fraction_agree=frac, n_windows=len(w),
                                   max_z=max([x.get("z", float("nan")) for x in w], default=None),
                                   max_ks=max([x.get("ks", float("nan")) for x in w], default=None)), reasons)


def _e2(r, th):
    if not r:
        return _gate(None, {}, ["no e2 input"])
    reasons = []
    if r.get("burn_in_method") != th["e2_burn_in_method"]:
        reasons.append("burn-in not by %s detection (%s)" % (th["e2_burn_in_method"], r.get("burn_in_method")))
    w = r.get("windows", [])
    n_noeq = sum(1 for x in w if x.get("equilibrated") is False)
    if n_noeq:
        reasons.append("equilibration not detected (t0 at the search limit) in %d of %d windows" % (n_noeq, len(w)))
    good = [bool(_finite(x.get("drift_z")) and x["drift_z"] <= th["e2_drift_z_max"]) for x in w]
    frac = sum(good) / len(good) if good else 0.0
    if not w:
        reasons.append("no drift values")
    elif frac < th["e2_window_fraction"]:
        reasons.append("windows with half-drift z <= %.1f: %.2f < %.2f" % (th["e2_drift_z_max"], frac, th["e2_window_fraction"]))
    return _gate(not reasons, dict(window_fraction_ok=frac, windows_without_equilibration=n_noeq, max_drift_z=max([x.get("drift_z", float("nan")) for x in w], default=None),
                                   burn_in_method=r.get("burn_in_method")), reasons)


def _e3(r, th):
    if not r:
        return _gate(None, {}, ["no e3 input"])
    reasons = []
    w = r.get("windows", [])
    if not w:
        reasons.append("no window ESS")
    ess_min = min([x.get("ess", 0.0) for x in w], default=None)
    run_min = min([x.get("n_over_tau", 0.0) for x in w], default=None)
    n_bad_ess = sum(1 for x in w if not x.get("ess", 0.0) >= th["e3_ess_min"])
    n_bad_run = sum(1 for x in w if not x.get("n_over_tau", 0.0) >= th["e3_run_length_over_tau_min"])
    if n_bad_ess:
        reasons.append("%d of %d windows with ESS < %g (min %.1f)" % (n_bad_ess, len(w), th["e3_ess_min"], ess_min))
    if n_bad_run:
        reasons.append("%d of %d windows with N/tau < %g (min %.1f)" % (n_bad_run, len(w), th["e3_run_length_over_tau_min"], run_min))
    bins = r.get("bins", [])
    n_bad_bins = sum(1 for x in bins if not x.get("thinned_count", 0) >= th["e3_bin_count_min"])
    if not bins:
        reasons.append("no bin counts")
    elif (len(bins) - n_bad_bins) / len(bins) < th["e3_bin_fraction"]:
        reasons.append("%d of %d used bins with fewer than %g thinned samples" % (n_bad_bins, len(bins), th["e3_bin_count_min"]))
    return _gate(not reasons, dict(ess_min=ess_min, n_over_tau_min=run_min, windows_below_ess=n_bad_ess, bins_used=len(bins),
                                   bins_below_count=n_bad_bins), reasons)


def _e4(r, th):
    if not r:
        return _gate(None, {}, ["no e4 input"])
    reasons = []
    pl = r.get("plateau", [])
    if not pl:
        reasons.append("no block-averaging result")
    elif sum(1 for p in pl if p) / len(pl) < th["e4_plateau_fraction"]:
        reasons.append("block-averaging plateau missing for %d of %d reported means" % (sum(1 for p in pl if not p), len(pl)))
    ci = r.get("dg_ci", [])
    widths = [x.get("width") for x in ci]
    if not ci:
        reasons.append("no delta-G bootstrap interval")
    for x in ci:
        if not _finite(x.get("width")):
            reasons.append("delta-G interval undefined at q_fold=%s" % x.get("q_fold"))
        elif x["width"] > th["e4_dg_ci_width_max"]:
            reasons.append("delta-G 95%% interval width %.2f kT > %.1f" % (x["width"], th["e4_dg_ci_width_max"]))
    return _gate(not reasons, dict(n_means=len(pl), n_plateau=sum(1 for p in pl if p), dg_ci_widths=widths), reasons)


def _e5(r, th):
    if not r:
        return _gate(None, {}, ["no e5 input"])
    reasons = []

    def chk(key, thr, label, upper=True):
        v = r.get(key)
        if not _finite(v):
            reasons.append("%s undefined (%s)" % (label, v))
        elif (upper and v > thr) or (not upper and v < thr):
            reasons.append("%s = %.3g %s %g" % (label, v, ">" if upper else "<", thr))
    chk("half_dF_max", th["e5_dF_max"], "max |dF| between halves (kT)")
    if "seed_dF_max" in r:
        chk("seed_dF_max", th["e5_dF_max"], "max |dF| between seeds (kT)")
    chk("wham_mbar_dG_diff", th["e5_wham_mbar_max"], "|dG WHAM - dG MBAR| (kT)")
    chk("overlap_min", th["e5_overlap_min"], "min neighbour overlap", upper=False)
    return _gate(not reasons, {k: r.get(k) for k in ("half_dF_max", "seed_dF_max", "wham_mbar_dG_diff", "overlap_min")}, reasons)


def _e6(r, th):
    if not r:
        return _gate(None, {}, ["no e6 input"])
    reasons = []
    sc = r.get("scan", {})
    if not r.get("q_fold_from_structure", False):
        reasons.append("q_fold not defined from the structure")
    if not sc.get("all_defined", False):
        reasons.append("delta-G undefined at some threshold (empty state)")
    elif not _finite(sc.get("range")) or sc["range"] > th["e6_range_max"]:
        reasons.append("delta-G range over q_fold +-2 = %s kT > %g" % (sc.get("range"), th["e6_range_max"]))
    return _gate(not reasons, dict(range=sc.get("range"), values=sc.get("values"), q_fold_from_structure=r.get("q_fold_from_structure")), reasons)


def _e7(r, th):
    if not r:
        return _gate(None, {}, ["no e7 input"])
    c, b = r.get("committor"), r.get("bic")
    if c is None and b is None:
        return _gate(None, {}, ["neither committor test nor BIC screening supplied"])
    ok_c = bool(c and c.get("adequate") and c.get("shots_ok", False))
    ok_b = bool(b and b.get("adequate"))
    reasons = []
    if not (ok_c or ok_b):
        reasons.append("coordinate not sufficient: committor %s, BIC %s" % (None if c is None else c.get("adequate"), None if b is None else b.get("adequate")))
    return _gate(ok_c or ok_b, dict(committor=c, bic=b), reasons)


def _e8(r, th):
    if not r:
        return _gate(None, {}, ["no e8 input"])
    m = r.get("method", "exchange")
    reasons = []
    if m == "exchange":
        sw = r.get("swap", {})
        if not (_finite(sw.get("median")) and sw["median"] >= th["e8_swap_median_min"]):
            reasons.append("median swap acceptance %s < %g" % (sw.get("median"), th["e8_swap_median_min"]))
        if not (_finite(sw.get("min")) and sw["min"] >= th["e8_swap_pair_min"]):
            reasons.append("minimum pair acceptance %s < %g" % (sw.get("min"), th["e8_swap_pair_min"]))
        rt = r.get("round_trips", {})
        need = th["e8_round_trips_min"]
        val = rt.get("min") if th["e8_round_trips_rule"] == "all" else rt.get("median")
        if val is None or val < need:
            reasons.append("coordinate-space round trips (%s over replicas) = %s < %d" % (th["e8_round_trips_rule"], val, need))
        if r.get("rule_ok") is False:
            reasons.append("swap-rule check failed")
        return _gate(not reasons, dict(method=m, swap=sw, round_trips=rt, rule_ok=r.get("rule_ok")), reasons)
    if m == "ffs":
        if r.get("n_flux_estimates", 0) < 2:
            reasons.append("fewer than 2 independent flux estimates")
        if not r.get("block_error_reported", False):
            reasons.append("no block error on interface probabilities")
        return _gate(not reasons, dict(method=m, n_flux_estimates=r.get("n_flux_estimates")), reasons)
    if m == "msm":
        if not r.get("its_flat", False):
            reasons.append("implied timescales not flat in lag")
        if not r.get("ck_pass", False):
            reasons.append("Chapman-Kolmogorov test failed")
        return _gate(not reasons, dict(method=m), reasons)
    return _gate(None, {}, ["unknown e8 method %r" % m])


def _e9(r, th):
    if not r:
        return _gate(None, {}, ["no e9 input"])
    reasons = []
    if not r.get("known_answer_reproduced", False):
        reasons.append("known answer not reproduced")
    if not r.get("wrong_rule_detected", False):
        reasons.append("deliberately wrong rule not detected")
    return _gate(not reasons, dict(r), reasons)


_GATES = (("E1", "e1", _e1), ("E2", "e2", _e2), ("E3", "e3", _e3), ("E4", "e4", _e4), ("E5", "e5", _e5),
          ("E6", "e6", _e6), ("E7", "e7", _e7), ("E8", "e8", _e8), ("E9", "e9", _e9))


def evaluate_gates(results, thresholds=None):
    """Pass / fail / not-evaluated per gate E1-E9 with the numbers (see module docstring for the results schema)."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        unknown = set(thresholds) - set(th)
        if unknown:
            raise KeyError("unknown thresholds: %s" % sorted(unknown))
        th.update(thresholds)
    out = {}
    for name, key, fn in _GATES:
        out[name] = fn(results.get(key), th)
    failed = [g for g, v in out.items() if v["passed"] is False]
    missing = [g for g, v in out.items() if v["passed"] is None]
    out["summary"] = dict(all_pass=bool(not failed and not missing), failed=failed, not_evaluated=missing,
                          passed=[g for g in (n for n, _k, _f in _GATES) if out[g]["passed"]], thresholds=th)
    return out


def format_report(verdict):
    lines = []
    for g in (n for n, _k, _f in _GATES):
        v = verdict[g]
        tag = {True: "PASS", False: "FAIL", None: "n/e "}[v["passed"]]
        lines.append("%s %s  %s" % (g, tag, "; ".join(v["reasons"])))
    s = verdict["summary"]
    lines.append("ALL PASS: %s  failed=%s not_evaluated=%s" % (s["all_pass"], s["failed"], s["not_evaluated"]))
    return "\n".join(lines)
