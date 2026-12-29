#!/usr/bin/env python3
"""
Rung L1a of PROTOCOL_umbrex.md: end-to-end distance of a DNA ssDNA 15-mer (test/DNA/SSDNA15), 300 K, windows c = 3.0 .. 9.0 step 0.4 (16), k = 1.0 (beta k = 10).
Prepares inputs for oxDNA_umbrex from two independent UNBIASED trajectories A and B (frames with the end-to-end distance d of particles 0 and 14):
every window starts from the frame of its own pool whose d is nearest the window centre (seeds_A, seeds_B). A single ssDNA has no two metastable sides, so the
two-start check of E1 is a replicate check from independent unbiased pools (PROTOCOL amendment A4); the input files are input_<A|B>_<rule>, rule = metropolis | never (independent windows).
    make_b5.py --a TRAJ [TRAJ ...] --b TRAJ [TRAJ ...] --out DIR [--blocks 4000 --block-steps 5000 --equil 200]
"""
import argparse, os
import numpy as np

N = 15


def frames(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n = N + 3
    for i in range(0, len(lines) - n + 1, n):
        yield lines[i:i + n]


def dist(fr):
    X = np.array([[float(x) for x in l.split()[:3]] for l in fr[3:]])
    return float(np.linalg.norm(X[14] - X[0]))   # PBC = 0 in the restraint: the chain does not wrap in the large box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=4000)
    ap.add_argument("--block-steps", type=int, default=5000)
    ap.add_argument("--equil", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    centers = [3.0 + 0.4 * j for j in range(16)]
    here = os.path.dirname(os.path.abspath(__file__))
    for side, trajs in (("A", a.a), ("B", a.b)):
        allfr = [fr for p in trajs for fr in frames(p)]
        d = np.array([dist(fr) for fr in allfr])
        sd = os.path.join(a.out, "seeds_" + side)
        os.makedirs(sd, exist_ok=True)
        with open(os.path.join(sd, "seeds.tsv"), "w") as tsv:
            for r, c in enumerate(centers):
                k = int(np.argmin(np.abs(d - c)))
                open(os.path.join(sd, "conf_%d.dat" % r), "w").write("\n".join(allfr[k]) + "\n")
                tsv.write("%d\t%.1f\tframe %d\td = %.3f\n" % (r, c, k, d[k]))
        print(side, "frames", len(d), "d range %.2f .. %.2f" % (d.min(), d.max()))
    base = open(os.path.join(here, "input_base")).read()
    for side in ("A", "B"):
        for rule in ("metropolis", "never"):
            with open(os.path.join(a.out, "input_%s_%s" % (side, rule)), "w") as f:
                f.write(base)
                f.write("""umbrex_pair = 0, 14
umbrex_pbc = false
umbrex_centers = %s
umbrex_stiff = 1.0
umbrex_block_steps = %d
umbrex_blocks = %d
umbrex_equil_blocks = %d
umbrex_seed = %d
umbrex_rule = %s
umbrex_ckpt_every = 100
umbrex_outdir = out_%s_%s
umbrex_seed_conf = seeds_%s/conf_%%d.dat
umbrex_log_energy = true
""" % (", ".join("%.1f" % c for c in centers), a.block_steps, a.blocks, a.equil, a.seed, rule, side, rule, side))


if __name__ == "__main__":
    main()
