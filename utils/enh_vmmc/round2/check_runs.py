#!/usr/bin/env python3
"""A-R2 item 6 and gate G2 per run: round trips 0 <-> nmax, reweighted bound fraction per run and side, OP bookkeeping.
usage (cwd = run root): check_runs.py SYS NMAX THR"""
import glob, sys, numpy as np, os, math
s, nmax, thr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
nop = 2 if s == 'B1' else 1
def weights(p):
    return {tuple(map(int, l.split()[:nop])): float(l.split()[nop]) for l in open(p) if l[0] != '#'}
tot = bad = 0
res = {}
for rd in sorted(glob.glob(s + '/runs/prod/*')):
    w = weights(rd + '/weights.txt')
    last = None; trips = 0; hit0 = False; hitmax = False; num = den = 0.0
    for k, c in enumerate(sorted(glob.glob(rd + '/c[0-9]*'))):
        e = np.loadtxt(c + '/energy.dat', ndmin=2)
        o = np.loadtxt(c + '/op_series.dat', ndmin=2)
        idx = {int(x): i for i, x in enumerate(e[:, 0])}
        ratio = int(round((len(e) - 1) / (len(o) - 1)))
        sub = e[::ratio][:len(o)]
        bond = sub[:, -1 - nop].astype(int)
        tot += len(sub); bad += int((bond != o[:len(sub), 0].astype(int)).sum())
        st = e[1 if k else 0:, -1 - nop:-1].astype(int)
        for t in map(tuple, st):
            v = 1.0 / w[t]
            den += v; num += v * (t[0] >= thr)
            n = t[0]
            if n == 0 or n == nmax:
                hit0 |= n == 0; hitmax |= n == nmax
                if last is not None and n != last: trips += 1
                last = n
    T = os.path.basename(rd).split('_')[0]
    res.setdefault(T, []).append((os.path.basename(rd), trips, hit0, hitmax, num / den))
for T, l in res.items():
    print(T, 'runs', len(l), 'passages total', sum(x[1] for x in l), 'min per run', min(x[1] for x in l), 'all hit 0', all(x[2] for x in l), 'all hit max', all(x[3] for x in l))
    for side in sorted(set(x[0].split('_')[1] for x in l)):
        v = [x[4] for x in l if x[0].split('_')[1] == side]
        print('   ', side, 'P(n>=%d) per run' % thr, ' '.join('%.3f' % a for a in v), 'mean %.3f' % np.mean(v))
print('G2 compared', tot, 'mismatch', bad)
