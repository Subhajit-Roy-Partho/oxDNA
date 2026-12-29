#!/usr/bin/env python3
"""
Starting configurations for window-exchange runs from a pool of oxDNA configurations: window r gets the pool member whose restrained distance
(particles p, q, minimum image in the box of the file) is nearest its centre (ties: lower pool index; --rank k takes the k-th nearest, k = 1 is the nearest).
Files are copied unchanged to OUTDIR/conf_<r>.dat and the choice is written to OUTDIR/seeds.tsv (window, centre, file, distance, md5).

    make_pool_seeds.py [--pair 7 24 | --pairs 5:26,6:25,...] --centers 1.2,2.2,... --outdir seeds POOL_FILE [POOL_FILE ...]
The oxDNA input then uses  umbrex_seed_conf = seeds/conf_%d.dat
"""
import argparse, hashlib, os, shutil
import numpy as np


def read_first_frame(path):
    with open(path) as f:
        lines = [next(f) for _ in range(3)]
        box = np.array([float(x) for x in lines[1].split("=")[1].split()[:3]])
        rows = []
        for line in f:
            if line.startswith("t ="):
                break
            if line.strip():
                rows.append([float(x) for x in line.split()[:3]])
    return box, np.array(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", nargs="+")
    ap.add_argument("--pair", nargs=2, type=int, default=None)
    ap.add_argument("--pairs", default=None, help="i:j,k:l,... use the MEAN distance of these pairs instead of one pair")
    ap.add_argument("--centers", required=True, help="comma separated window centres")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--rank", type=int, default=1, help="1 = nearest pool member, 2 = second nearest, ...")
    a = ap.parse_args()
    centers = [float(c) for c in a.centers.split(",")]
    d = []
    for f in a.pool:
        box, X = read_first_frame(f)
        prs = [tuple(int(x) for x in t.split(":")) for t in a.pairs.split(",")] if a.pairs else [tuple(a.pair)]
        ds = []
        for i, j in prs:
            v = X[j] - X[i]
            v -= box * np.round(v / box)
            ds.append(float(np.linalg.norm(v)))
        d.append(float(np.mean(ds)))
    d = np.array(d)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "seeds.tsv"), "w") as tsv:
        tsv.write("window\tcentre\tfile\tdistance\tmd5\n")
        for r, c in enumerate(centers):
            order = np.argsort(np.abs(d - c), kind="stable")
            k = order[min(a.rank - 1, len(order) - 1)]
            dst = os.path.join(a.outdir, "conf_%d.dat" % r)
            shutil.copyfile(a.pool[k], dst)
            md5 = hashlib.md5(open(dst, "rb").read()).hexdigest()
            tsv.write("%d\t%g\t%s\t%.4f\t%s\n" % (r, c, a.pool[k], d[k], md5))
    print("wrote", a.outdir)


if __name__ == "__main__":
    main()
