#!/usr/bin/env python3
"""Make a dissociated start configuration from an associated one: translate the nucleotides listed in
--move (comma list or a-b ranges) by --shift (3 numbers, simulation units), orientations unchanged.
Refuses if the smallest centre-of-mass distance between moved and unmoved nucleotides is < --min-dist."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import confio


def parse_sel(s):
    out = []
    for tok in s.split(","):
        if "-" in tok:
            a, b = tok.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conf"); ap.add_argument("out")
    ap.add_argument("--move", required=True)
    ap.add_argument("--shift", nargs=3, type=float, required=True)
    ap.add_argument("--min-dist", type=float, default=3.0)
    a = ap.parse_args()
    c = confio.read_conf(a.conf)
    mv = parse_sel(a.move)
    rest = [i for i in range(len(c["x"])) if i not in set(mv)]
    c["x"][mv, :3] += np.array(a.shift)
    d = confio.min_com_distance(c, None, mv, rest)
    print("min COM distance moved/unmoved: %.3f su" % d)
    if d < a.min_dist:
        sys.exit("refusing: distance %.3f < %.3f" % (d, a.min_dist))
    confio.write_conf(a.out, c)


if __name__ == "__main__":
    main()
