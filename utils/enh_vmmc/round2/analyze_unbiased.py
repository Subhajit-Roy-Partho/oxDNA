#!/usr/bin/env python3
"""Unbiased (no weights) two-state analysis, amendment A-R2 item 3 / A-R3b (MD).
usage: analyze_unbiased.py --thr k [--skip-frac f] --mode vmmc|md  rundir...
Per run: n(t) series; two-state label = n >= thr. Pooled ratio r = time(n>=thr)/time(n<thr); error = jackknife over runs.
Transitions = number of passages between the 'core' states n==0 and n>=high (hysteresis count, both directions).
Burn-in: initial skip-frac of each run plus everything before nothing else (runs start on both sides)."""
import argparse, glob, os, numpy as np, math
ap = argparse.ArgumentParser()
ap.add_argument('--thr', type=int, default=1); ap.add_argument('--high', type=int, default=4)
ap.add_argument('--skip-frac', type=float, default=0.1); ap.add_argument('--mode', default='vmmc'); ap.add_argument('runs', nargs='+')
a = ap.parse_args()
def series(d):
    if a.mode == 'md':
        return np.array([int(l.split()[0]) for l in open(d + '/op.dat') if l.strip()])
    out = []
    for k, c in enumerate(sorted(glob.glob(d + '/c[0-9]*'))):
        e = np.loadtxt(c + '/energy.dat', ndmin=2)
        out.append(e[1 if k else 0:, -2].astype(int))   # bond column (single order parameter)
    return np.concatenate(out)
def passages(s):
    last = None; n = 0
    for x in s:
        side = 0 if x == 0 else (1 if x >= a.high else None)
        if side is None: continue
        if last is not None and side != last: n += 1
        last = side
    return n
tb = []; tu = []
for d in sorted(a.runs):
    s = series(d); s = s[int(a.skip_frac * len(s)):]
    b = int((s >= a.thr).sum()); tb.append(b); tu.append(len(s) - b)
    print(f'{os.path.basename(d):28s} samples {len(s):8d} frac {b/len(s):.3f} passages {passages(s)}')
tb = np.array(tb, float); tu = np.array(tu, float); n = len(tb)
lnr = math.log(tb.sum() / tu.sum()) if tb.sum() and tu.sum() else float('nan')
jk = np.array([math.log((tb.sum() - tb[i]) / (tu.sum() - tu[i])) for i in range(n) if tb.sum() > tb[i] and tu.sum() > tu[i]])
se = math.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum()) if len(jk) > 1 else float('nan')
print(f'POOLED thr {a.thr} P {tb.sum()/(tb.sum()+tu.sum()):.4f} ln_r {lnr:.4f} jackknife_se {se:.4f} runs {n}')
