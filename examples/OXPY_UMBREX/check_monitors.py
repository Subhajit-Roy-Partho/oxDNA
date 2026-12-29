#!/usr/bin/env python3
"""
Regression check of the pair_count monitors of oxDNA_umbrex: recompute them with numpy from the checkpoint configuration of a block and compare with the series row of the same block.
    check_monitors.py RUN_DIR BLOCK NAME=i:j,k:l,...  [NAME=...]     (cutoff 0.6, a1.a1 < -0.5, base site = pos + 0.4 a1; a1 = columns 4-6 of the configuration)
Exit code 1 if any rank disagrees. (Added after the first C++ version used orientation.v1 instead of orientationT.v1 and counted the wrong pairs.)
"""
import glob, os, sys
import numpy as np

run, block = sys.argv[1], int(sys.argv[2])
mons = {a.split("=")[0]: [tuple(int(x) for x in p.split(":")) for p in a.split("=")[1].split(",")] for a in sys.argv[3:]}
bad = 0
for conf in sorted(glob.glob(os.path.join(run, "ckpt_rank*_%d.conf" % block))):
    rank = int(os.path.basename(conf).split("_")[1][4:])
    L = open(conf).read().split("\n")
    box = float(L[1].split("=")[1].split()[0])
    A = np.array([[float(x) for x in l.split()[:9]] for l in L[3:] if l.strip()])
    X, a1 = A[:, :3], A[:, 3:6]
    header = open(os.path.join(run, "series_rank%d.dat" % rank)).readline().lstrip("# ").split()
    row = None
    for line in open(os.path.join(run, "series_rank%d.dat" % rank)):
        if not line.startswith("#") and int(line.split()[0]) == block:
            row = dict(zip(header, line.split()))
    for name, pairs in mons.items():
        n = 0
        for i, j in pairs:
            d = (X[j] + 0.4 * a1[j]) - (X[i] + 0.4 * a1[i])
            d -= box * np.round(d / box)
            n += int(np.linalg.norm(d) < 0.6 and a1[i] @ a1[j] < -0.5)
        ok = abs(float(row[name]) - n) < 1e-9
        bad += not ok
        print("rank %2d %-6s series %s numpy %d %s" % (rank, name, row[name], n, "ok" if ok else "MISMATCH"))
sys.exit(1 if bad else 0)
