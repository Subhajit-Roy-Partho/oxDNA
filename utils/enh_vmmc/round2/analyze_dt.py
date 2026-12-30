#!/usr/bin/env python3
"""A-R5: mean potential energy per nucleotide of state-0 samples per time step (run-to-run SE). cwd = B3dt."""
import glob, numpy as np
for dt in ('0.001', '0.002', '0.003', '0.005'):
    u = []; k = []; n = []; fr = []
    for d in sorted(glob.glob('dt%s_s*' % dt)):
        e = np.loadtxt(d + '/energy.dat'); op = np.loadtxt(d + '/op.dat', usecols=0, dtype=int)
        m = min(len(e), len(op)); e, op = e[m // 5:m], op[m // 5:m]
        u.append(e[op == 0, 1].mean()); k.append(e[:, 2].mean()); n.append(int((op == 0).sum())); fr.append((op >= 4).mean())
    u = np.array(u)
    print('dt', dt, 'U0 %.5f se %.5f' % (u.mean(), u.std(ddof=1) / len(u) ** .5), 'K/3T %.5f' % (np.mean(k) / (3 * 343.15 / 3000)), 'n0', n, 'frac>=4', [round(float(x), 3) for x in fr])
