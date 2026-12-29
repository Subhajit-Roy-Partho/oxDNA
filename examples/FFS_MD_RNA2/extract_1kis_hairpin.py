#!/usr/bin/env python3
"""Cut hairpin A (strand 1, 16 nt, 5 stem pairs + 6 nt loop) out of a 1KIS kissing-complex configuration of oxRNA2.

    extract_1kis_hairpin.py 1kis.top 1kis.conf hairpin.top hairpin.dat

1kis.top / 1kis.conf: the PDB-derived 32-nt oxRNA2 model of 1KIS used by the oxRNA lanes (not part of this repository; see the lane
report for the source path). The PDB pairs of the stem are (0,15), (1,14), (2,13), (3,12), (4,11); the loop is nucleotides 5-10."""
import sys
import numpy as np

top, conf, top_out, conf_out = sys.argv[1:5]
lines = open(top).read().split("\n")
n_total, n_str = [int(x) for x in lines[0].split()]
strand1 = [l for l in lines[1:1 + n_total] if l.split()[0] == "1"]
with open(conf) as f:
    head = [next(f) for _ in range(3)]
    rows = np.array([[float(x) for x in l.split()] for l in f if l.strip()])
L = float(head[1].split("=")[1].split()[0])
n = len(strand1)
sub = rows[:n].copy()
pos = sub[:, 0:3]
for i in range(1, n):  # keep the strand in one piece (the file is not wrapped per strand)
    pos[i] += np.round((pos[i - 1] - pos[i]) / L) * L
box = 30.0
pos -= pos.mean(axis=0)
pos += box / 2
sub[:, 0:3] = pos
with open(top_out, "w") as f:
    f.write("%d 1\n" % n)
    for l in strand1:
        f.write(l + "\n")
with open(conf_out, "w") as f:
    f.write("t = 0\nb = %g %g %g\nE = 0 0 0\n" % (box, box, box))
    for r in sub:
        f.write(" ".join("%.10f" % x for x in r) + "\n")
print("hairpin of %d nt written" % n)
