#!/usr/bin/env python3
# vmmc_wham input for round 2: make_wham.py SYS(B1|B3) T  (run from r2/)
import glob, json, sys, os
s, T = sys.argv[1], int(sys.argv[2])
L = ["T_celsius = %d" % T, "nboot = 200", "rng_seed = 1"]
if s == "B1": L += ["thresholds = 1,2,3", "primary = 1", "c_box = 3.3585e-4", "nop = 2", "threshold_op = 0"]
else: L += ["thresholds = 1,2,4,6", "primary = 4"]
for rd in sorted(glob.glob("%s/runs/prod/T%d_*" % (s, T))):
    rd = os.path.abspath(rd)
    r = json.load(open(rd + "/run.json"))
    ens = sorted(os.path.dirname(x) + "/energy.dat" for x in glob.glob(rd + "/c[0-9][0-9][0-9]/done"))
    L.append("run = %s %s %d %s %s" % (os.path.basename(rd), r["side"], r["seed"], rd + "/weights.txt", " ".join(ens)))
print("\n".join(L))
