#!/usr/bin/env python3
"""Pre-production checks on PILOT data (pilot_T/*: 1e7-step runs at 310-345 K from a folded and an
unfolded start, produced to choose the production temperature).  Prints the numbers that go into
GO_NOGO_msm.md.  Usage: gonogo_checks.py <pilot_dir>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import enh_msm as E  # noqa: E402
from enh_msm.oxdna_io import distance, iter_frames, pair_distances  # noqa: E402

P = Path(sys.argv[1])
pairs = [(i, 17 - i) for i in range(6)]

# G3: engine hb_list count vs an independent geometric count (base-site distance < 0.6)
hb, geo, ee_o, ee_g = [], [], [], []
for s in ("folded", "unfolded"):
    for T in (310, 335, 345):
        o = np.loadtxt(P / f"{s}_T{T}/obs.dat")[1:]
        for k, (_, f) in enumerate(iter_frames(P / f"{s}_T{T}/trajectory.dat", 18)):
            if k % 10:
                continue
            geo.append(int((pair_distances(f, pairs, True) < 0.6).sum()))
            hb.append(o[k, 1]); ee_o.append(o[k, 2]); ee_g.append(distance(f, 0, 17))
hb, geo = np.array(hb), np.array(geo)
print(f"G3 hb_list vs geometric count: n={len(hb)} pearson={np.corrcoef(hb, geo)[0, 1]:.3f} "
      f"exact={np.mean(hb == geo):.2f} max|diff|={np.abs(hb - geo).max()}; "
      f"e2e engine vs python max|diff|={np.abs(np.array(ee_o) - np.array(ee_g)).max():.1e}")


# G6: stuck flag on real pilot data (macro sets from structure: F = hb >= 4.5, U = hb <= 1.5)
def feats(s, T):
    return np.loadtxt(P / f"{s}_T{T}/obs.dat")[1:, 1:3]


def sets_of(disc):
    c = disc.centers_ * disc.scale_
    return [np.where(c[:, 0] >= 4.5)[0], np.where(c[:, 0] <= 1.5)[0]]


cases = [
    ("folded-only (T=310,325,335; one side)", [feats("folded", T) for T in (310, 325, 335)], False),
    ("two sides, no crossing (folded_T335 + unfolded_T335)", [feats("folded", 335), feats("unfolded", 335)], False),
    ("two sides, one melting + one folding event (folded_T345, unfolded_T310): too few crossings for an MSM", [feats("folded", 345), feats("unfolded", 310)], False),
]
for name, runs, expect_ok in cases:
    d = E.KMeansDiscretizer(20, seed=0).fit(runs)
    rep = E.stuck_report(d.assign(runs), 4, sets=sets_of(d))
    print(f"G6 {name}: ok={rep.ok} codes={rep.codes()} expected_ok={expect_ok} -> {'PASS' if rep.ok == expect_ok else 'FAIL'}")
