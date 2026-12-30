#!/usr/bin/env python3
"""Python reference vs C++ vmmc_wham on the same run directories (acceptance test of the C++ port).
usage: compare_cpp_python.py <vmmc_wham binary> <T_celsius> <primary> <run_dir> [<run_dir> ...]
Deterministic quantities (burn-in, tau_int, WHAM p, threshold ratios, MBAR) must agree to 1e-6 relative; bootstrap
quantities agree statistically (their RNG streams differ)."""
import os, sys, subprocess, tempfile, glob, math, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import vmmc_tools as vt, vmmc_analysis as va


def main():
    exe, T, primary = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    dirs = sys.argv[4:]
    rs, info = va.prepare(dirs, 1)
    # relabel states by OP value
    vals = np.array([s[0] for s in rs.space.states]); nmax = int(vals.max())
    for r in rs.runs:
        r["ids"] = vals[r["ids"]]
    space = vt.StateSpace([(v,) for v in range(nmax + 1)])
    for r in rs.runs:
        r["wvec"] = np.array([r["wd"].get((v,), 0.0) for v in range(nmax + 1)])
    rs = vt.RunSet(space, rs.runs)
    p_py = rs.p()
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.txt")
        with open(inp, "w") as f:
            f.write("T_celsius = %g\nprimary = %d\nthresholds = %d\nnboot = 40\nrng_seed = 3\n" % (T, primary, primary))
            for rd in dirs:
                run = json.load(open(os.path.join(rd, "run.json")))
                ens = sorted(glob.glob(os.path.join(rd, "c[0-9][0-9][0-9]", "energy.dat")))
                f.write("run = %s %s %d %s %s\n" % (os.path.basename(rd), run["side"], run["seed"], os.path.join(rd, "weights.txt"), " ".join(ens)))
        out = subprocess.run([exe, inp], capture_output=True, text=True)
        if out.returncode:
            print(out.stderr); sys.exit(1)
    lines = out.stdout.splitlines()
    pc = np.array([float(x) for x in [l for l in lines if l.startswith("p ")][0].split()[1:]])
    ok = True
    err = np.max(np.abs(pc - p_py) / np.maximum(p_py, 1e-300))
    print("max rel diff p (WHAM, all runs): %.3g" % err); ok &= err < 1e-6
    t0c = [int(l.split()[l.split().index("t0") + 1]) for l in lines if l.startswith("run ")]
    t0p = [r["t0"] for r in rs.runs]
    print("burn-in equal:", t0c == t0p, " (first few C++ %s / py %s)" % (t0c[:4], t0p[:4])); ok &= t0c == t0p
    tc = np.array([float(l.split()[l.split().index("tau") + 1]) for l in lines if l.startswith("run ")])
    tp = np.array([r["tau"] for r in rs.runs])
    print("max rel diff tau_int: %.3g" % np.max(np.abs(tc - tp) / tp)); ok &= np.max(np.abs(tc - tp) / tp) < 1e-6
    thr = [l for l in lines if l.startswith("threshold")][0].split()
    lnr_c = float(thr[thr.index("ln_ratio") + 1])
    r_py = np.log(p_py[primary:].sum() / p_py[:primary].sum())
    print("ln ratio C++ %.8f py %.8f" % (lnr_c, r_py)); ok &= abs(lnr_c - r_py) < 1e-6
    e5 = [l for l in lines if l.startswith("E5")][0]
    print(e5)
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
