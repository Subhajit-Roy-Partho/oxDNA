#!/usr/bin/env python3
"""Brute-force rates of a hairpin from unbiased FFS_MD runs that print the bond order parameter (energy.dat column 5).

    analyze_bf.py <print_every_steps> <nb_unfolded_max> <nb_folded_min> energy1.dat energy2.dat ...

Labels frames by the last visited of U = {nb <= nb_unfolded_max} and F = {nb >= nb_folded_min}; see utils/ffs/bf_rates.py. The first
output of each file is dropped (order parameters are evaluated after a step) and the first 5 % of each run is discarded as burn-in."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils", "ffs"))
import bf_rates  # noqa: E402

every, nu, nf = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
trajs = []
for fn in sys.argv[4:]:
    nb = np.loadtxt(fn)[:, 4].astype(int)[1:]
    trajs.append(nb[len(nb) // 20:])
out = bf_rates.summarize(trajs, lambda v: v <= nu, lambda v: v >= nf, every)
pop = np.bincount(np.concatenate(trajs), minlength=6) / sum(len(t) for t in trajs)
print("nb populations", np.round(pop, 4))
for k, v in out.items():
    print("%-18s %s" % (k, v))
