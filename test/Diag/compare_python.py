#!/usr/bin/env python3
"""Compare the JSON of `oxDNA_diag task=umbrella` with the JSON of the Python reference (enh_diag.replay) on the same data.

Usage: compare_python.py python_replay.json cell cpp_result.json
Deterministic quantities (burn-in, tau, ESS, delta-G from WHAM and MBAR, thinned counts, round trips, gate verdicts) are
compared with a tight tolerance; the Bayesian-bootstrap interval uses a different random stream and is compared loosely
(each end within 1 kT).  Exit status 1 if anything differs."""
import json, math, sys

py = json.load(open(sys.argv[1]))[sys.argv[2]]["sets"]
cpp = json.load(open(sys.argv[3]))
STATUS = {"pass": True, "fail": False, "not_evaluated": None}
bad, n = [], 0


def close(a, b, rtol, atol):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)


def chk(name, a, b, rtol=1e-6, atol=1e-9):
    global n
    n += 1
    if isinstance(a, list):
        ok = len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    else:
        ok = close(a, b, rtol, atol)
    if not ok:
        bad.append((name, a if not isinstance(a, list) else a[:6], b if not isinstance(b, list) else b[:6]))


for s in cpp["sets"]:
    lab = s["label"]
    p = py[lab]
    d, r = p["details"], p["results"]
    chk(lab + " burn", d["burn"], s["burn"])
    chk(lab + " t0 per window", d["t0_per_window"], s["t0_per_window"])
    chk(lab + " delta_g (WHAM)", d["delta_g"], s["delta_g_kT"], atol=1e-6)
    chk(lab + " delta_g (MBAR)", d["delta_g_mbar"], s["delta_g_mbar_kT"], atol=1e-6)
    chk(lab + " tau per window", d["tau_per_window"], s["tau_per_window"], rtol=1e-7)
    chk(lab + " ESS per window", d["ess_per_window"], s["ess_per_window"], rtol=1e-7)
    chk(lab + " block plateau", [int(x) for x in d["block_plateau_windows"]], [int(x) for x in s["block_plateau"]])
    chk(lab + " thinned counts", d["thinned_counts"], s["thinned_counts"])
    sc = d["delta_g_scan"]["values"]
    chk(lab + " delta_g scan", [sc[k] for k in sorted(sc, key=float)], s["delta_g_scan_values_kT"], atol=1e-6)
    rt = r["e8"]["round_trips"]
    chk(lab + " label trips (all blocks)", rt["label_space_all_blocks_total"], s["label_trips_all_blocks"])
    chk(lab + " label trips (post burn)", rt["label_space_post_burn_total"], s["label_trips_post_burn"])
    for g in ["E%d" % i for i in range(1, 10)]:
        a = p["verdict"][g]["passed"]
        b = STATUS[s["gates"][g]["status"]]
        n += 1
        if a != b:
            bad.append((lab + " gate " + g, a, b))
    # bootstrap (different random stream): compare the interval ends loosely
    boots = d["delta_g_bootstrap"]
    mid = sorted(boots, key=float)[1]
    for end in ("lo", "hi"):
        pv, cv = boots[mid][end], s["bootstrap_" + end]
        n += 1
        if (pv is None) != (cv is None) or (pv is not None and abs(pv - cv) > 1.0):
            bad.append((lab + " bootstrap " + end, pv, cv))
print("%s: %d comparisons, %d mismatches" % (sys.argv[2], n, len(bad)))
for b in bad:
    print("  MISMATCH", b)
sys.exit(1 if bad else 0)
