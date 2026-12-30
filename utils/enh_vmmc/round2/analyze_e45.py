#!/usr/bin/env python3
"""Folded hairpin at 45 C: mean U per nucleotide, MD per time step vs unbiased VMMC (run-to-run SE, first 10 % dropped). cwd = B3e."""
import glob, numpy as np
def rep(name, per):
    u = np.array([p[0] for p in per])
    print(name, 'U %.5f se %.5f runs %d' % (u.mean(), u.std(ddof=1) / len(u) ** .5, len(u)), 'per-run', np.round(u, 4).tolist(),
          'K/3T', None if per[0][1] is None else round(float(np.mean([p[1] for p in per]) / (3 * 318.15 / 3000)), 5),
          'frac n=6', round(float(np.mean([p[2] for p in per])), 4), 'min frac n>=4', round(min(p[3] for p in per), 4))
for dt in ('0.001', '0.003', '0.005'):
    per = []
    for d in sorted(glob.glob('dt%s_s*' % dt)):
        e = np.loadtxt(d + '/energy.dat'); op = np.loadtxt(d + '/op.dat', usecols=0, dtype=int)
        m = min(len(e), len(op)); e, op = e[m // 10:m], op[m // 10:m]
        per.append((e[:, 1].mean(), e[:, 2].mean(), (op == 6).mean(), (op >= 4).mean()))
    rep('MD dt ' + dt, per)
per = []
for d in sorted(glob.glob('runs/vm/*')):
    a = np.concatenate([np.loadtxt(c + '/energy.dat', usecols=(1, -2))[1:] for c in sorted(glob.glob(d + '/c[0-9]*'))])
    a = a[len(a) // 10:]; s = a[:, 1].astype(int)
    per.append((a[:, 0].mean(), None, (s == 6).mean(), (s >= 4).mean()))
rep('VMMC', per)
