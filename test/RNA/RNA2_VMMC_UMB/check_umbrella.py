#!/usr/bin/env python3
"""Checks of the VMMC umbrella features added by the VMMCUMB lane (run from anywhere):
  python3 check_umbrella.py <oxDNA binary> <vmmc_wham binary>
1. a start state with weight 0 is refused (and allowed with allow_zero_weight_start = true)
2. the incrementally tracked order parameter equals the from-scratch `order_parameters` observable (and
   check_ops_every runs without error) on an RNA2 duplex
3. vmmc_wham recovers the known distribution of a toy chain sampled with weights (and a wrong weights file is detected)
"""
import os, subprocess, sys, tempfile, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OX, WHAM = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ok = True


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-62s %s %s" % (name, "PASS" if cond else "FAIL", extra))


with tempfile.TemporaryDirectory() as td:
    for f in ("rna8.top", "init.dat", "op.txt", "wfile.txt"):
        shutil.copy(os.path.join(HERE, f), td)
    os.makedirs(os.path.join(td, "VMMC"))
    inp = open(os.path.join(HERE, "VMMC", "quick_input")).read()
    inp = inp.replace("../../../../rna_sequence_dependent_parameters.txt", os.path.join(HERE, "../../..", "rna_sequence_dependent_parameters.txt"))
    inp = inp.replace("steps = 2e5", "steps = 4e4")
    inp += "data_output_1 = {\nname = ops.dat\nprint_every = 1000\ncol_1 = {\ntype = order_parameters\nop_file = ../op.txt\n}\n}\n"
    vm = os.path.join(td, "VMMC")
    open(os.path.join(vm, "input"), "w").write(inp)
    r = run([OX, "input"], vm)
    report("2. RNA2 umbrella run with check_ops_every exits 0", r.returncode == 0, r.stdout[-200:] if r.returncode else "")
    e = np.loadtxt(os.path.join(vm, "energy.dat"))
    o = np.loadtxt(os.path.join(vm, "ops.dat"))
    n = min(len(e), len(o))
    mism = int(np.sum(e[:n, -2].astype(int) != o[:n].astype(int)))
    report("2. internal OP state == from-scratch OP (%d samples)" % n, mism == 0, "mismatches=%d" % mism)
    # 1. zero-weight start
    start_state = int(e[0, -2])
    w = open(os.path.join(td, "wfile.txt")).read().splitlines()
    w[start_state] = "%d 0.0" % start_state
    open(os.path.join(td, "wzero.txt"), "w").write("\n".join(w) + "\n")
    open(os.path.join(vm, "input_z"), "w").write(inp.replace("../wfile.txt", "../wzero.txt").replace("steps = 4e4", "steps = 1000"))
    r = run([OX, "input_z"], vm)
    report("1. zero-weight start state refused", r.returncode != 0 and "weight 0" in (r.stdout + r.stderr))
    open(os.path.join(vm, "input_z2"), "w").write(open(os.path.join(vm, "input_z")).read() + "allow_zero_weight_start = true\n")
    r = run([OX, "input_z2"], vm)
    report("1. allow_zero_weight_start = true restores the old behaviour", r.returncode == 0)

    # 3. toy chain with weights through vmmc_wham
    rng = np.random.default_rng(5)
    F = np.array([0, 3.0, 5.0, 6.5, 6.0, 4.0, 2.0, 0.5, 1.5])
    p = np.exp(-F); p /= p.sum()
    S = len(p)

    def chain(w, n, s0):
        tgt = p * w
        x = np.empty(n, int); s = s0
        for t in range(n):
            s2 = s + (1 if rng.random() < .5 else -1)
            if 0 <= s2 < S and tgt[s2] > 0 and rng.random() < min(1, tgt[s2] / tgt[s]):
                s = s2
            x[t] = s
        return x

    lines = ["T_celsius = 25", "primary = 1", "thresholds = 1", "nboot = 30"]
    for i, (w, s0, side) in enumerate([(1 / p, 0, "A"), (1 / p, S - 1, "B"), (1 / p, 0, "A"), (1 / p, S - 1, "B")]):
        x = chain(w, 60000, s0)
        ef = os.path.join(td, "e%d.dat" % i)
        with open(ef, "w") as f:
            for t, s in enumerate(x):
                f.write("%d -1.0 0 0 0 %d %.17g\n" % (t, s, w[s]))
        wf = os.path.join(td, "w%d.txt" % i)
        open(wf, "w").write("".join("%d %.17g\n" % (k, w[k]) for k in range(S)))
        lines.append("run = r%d %s %d %s %s" % (i, side, i, wf, ef))
    open(os.path.join(td, "wham.in"), "w").write("\n".join(lines) + "\n")
    r = run([WHAM, "wham.in"], td)
    out = r.stdout
    thr = [l for l in out.splitlines() if l.startswith("threshold")][0].split()
    lnr = float(thr[thr.index("ln_ratio") + 1])
    exact = np.log(p[1:].sum() / p[:1].sum())
    report("3. vmmc_wham ln ratio equals exact (|diff| < 0.25 kT)", abs(lnr - exact) < 0.25, "C++ %.3f exact %.3f" % (lnr, exact))
    # negative control: all-ones weights in the weights file while the runs used 1/p
    for i in range(4):
        open(os.path.join(td, "w%d.txt" % i), "w").write("".join("%d 1.0\n" % k for k in range(S)))
    r = run([WHAM, "wham.in"], td)
    thr = [l for l in r.stdout.splitlines() if l.startswith("threshold")][0].split()
    lnr_bad = float(thr[thr.index("ln_ratio") + 1])
    report("3. wrong weights file is detected (|diff| > 1 kT)", abs(lnr_bad - exact) > 1.0, "wrong %.3f" % lnr_bad)

# 4. two order parameters: states (a, b), a in 0..2, b in 0..1; bound := a >= 1
    Fab = {(a, b): f for (a, b), f in zip([(a, b) for b in range(2) for a in range(3)], [0, 2.5, 1.0, 1.5, 0.2, 3.0])}
    keys = sorted(Fab, key=lambda k: (k[1], k[0]))            # component 0 varies fastest, as in the weights files
    pk = np.array([np.exp(-Fab[k]) for k in keys]); pk /= pk.sum()
    wk = 1.0 / pk
    nbr = lambda i: [j for j in range(6) if abs(keys[i][0] - keys[j][0]) + abs(keys[i][1] - keys[j][1]) == 1]
    lines = ["nop = 2", "threshold_op = 0", "primary = 1", "thresholds = 1", "T_celsius = 25", "nboot = 20"]
    for ri, (s0, side) in enumerate([(0, "A"), (5, "B"), (0, "A"), (5, "B")]):
        x = np.empty(80000, int); sidx = s0
        for t in range(len(x)):
            c = nbr(sidx); j = c[rng.integers(len(c))]
            if rng.random() < min(1.0, (pk[j] * wk[j] * len(nbr(sidx))) / (pk[sidx] * wk[sidx] * len(nbr(j)))): sidx = j
            x[t] = sidx
        ef = os.path.join(td, "f%d.dat" % ri)
        with open(ef, "w") as f:
            for t, i in enumerate(x): f.write("%d -1 0 0 0 %d %d %.17g\n" % (t, keys[i][0], keys[i][1], wk[i]))
        wf = os.path.join(td, "g%d.txt" % ri)
        open(wf, "w").write("".join("%d %d %.17g\n" % (keys[i][0], keys[i][1], wk[i]) for i in range(6)))
        lines.append("run = q%d %s %d %s %s" % (ri, side, ri, wf, ef))
    open(os.path.join(td, "wham2.in"), "w").write("\n".join(lines) + "\n")
    r = run([WHAM, "wham2.in"], td)
    thr = [l for l in r.stdout.splitlines() if l.startswith("threshold")][0].split()
    lnr2 = float(thr[thr.index("ln_ratio") + 1])
    pb = sum(pk[i] for i in range(6) if keys[i][0] >= 1); exact2 = np.log(pb / (1 - pb))
    report("4. vmmc_wham with two order parameters (|diff| < 0.25 kT)", abs(lnr2 - exact2) < 0.25, "C++ %.3f exact %.3f" % (lnr2, exact2))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
