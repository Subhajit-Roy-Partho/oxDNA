#!/usr/bin/env python3
"""
Engine toy of the window-exchange tests (PROTOCOL L0b): two non-interacting LJ particles in a 40 su box whose distance d feels a user potential
(double well + walls) through a `meta_com_trap` grid. The distribution of d in a restrained window is known exactly:
    p_w(d) ~ d^2 exp(-beta [V_lin(d) + U_w(d)]),
V_lin = the linear interpolation of the grid (what the force uses). Writes input, topology, configuration, forces, config.json, analytic.json.

    python3 make_toy.py OUTDIR [--T 0.1] [--nwin 12] [--k-kT 12] [--start 3.8] [--spacing 0.4] [--barrier 6.0]
"""
import argparse
import json
import os

import numpy as np


def potential_kT(d, barrier=6.0):
    d = np.asarray(d, dtype=float)
    v = barrier * (((d - 6.0) / 1.6) ** 2 - 1.0) ** 2
    v = v + 100.0 * np.clip(3.2 - d, 0.0, None) ** 2          # wall against the LJ range of the particles
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--T", type=float, default=0.1)
    ap.add_argument("--nwin", type=int, default=12)
    ap.add_argument("--k-kT", type=float, default=12.0, help="stiffness in units of kT/su^2")
    ap.add_argument("--start", type=float, default=3.8)
    ap.add_argument("--spacing", type=float, default=0.4)
    ap.add_argument("--barrier", type=float, default=6.0)
    ap.add_argument("--block-steps", type=int, default=2000)
    ap.add_argument("--n-blocks", type=int, default=4000)
    ap.add_argument("--backend", default="CPU")
    ap.add_argument("--no-potential", action="store_true", help="no user potential: only the restraint windows (p(d) ~ d^2 exp(-beta U_w)); used to test the restraint alone, e.g. on CUDA")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    kT = a.T
    xmin, xmax, N = 2.0, 12.0, 2001
    grid = np.linspace(xmin, xmax, N)
    V = kT * potential_kT(grid, a.barrier)
    if a.no_potential:
        V = 0.0 * V
    gs = ",".join("%.10g" % v for v in V)
    with open(os.path.join(a.outdir, "topology.dat"), "w") as f:
        f.write("2 0\n")
    with open(os.path.join(a.outdir, "init.conf"), "w") as f:
        f.write("t = 0\nb = 40 40 40\nE = 0 0 0\n")
        f.write("17 20 20 1 0 0 0 0 1 0 0 0 0 0 0\n")
        f.write("23 20 20 1 0 0 0 0 1 0 0 0 0 0 0\n")
    with open(os.path.join(a.outdir, "forces_V.dat"), "w") as f:
        for mode in (1, 2):
            f.write("{\ntype = meta_com_trap\ngroup_name = toyV\np1a = 0\np2a = 1\nmode = %d\nPBC = 1\nxmin = %g\nxmax = %g\nN_grid = %d\npotential_grid = %s\n}\n" % (mode, xmin, xmax, N, gs))
    with open(os.path.join(a.outdir, "input"), "w") as f:
        f.write("""backend = %s
sim_type = MD
interaction_type = LJ
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
T = %g
dt = 0.005
verlet_skin = 0.2
steps = 1000000
topology = topology.dat
conf_file = init.conf
trajectory_file = trajectory.dat
energy_file = energy.dat
lastconf_file = last_conf.dat
refresh_vel = 1
no_stdout_energy = 1
restart_step_counter = 1
print_conf_interval = 1000000000
print_energy_every = 100000
time_scale = linear
external_forces = 1
external_forces_file = forces_V.dat
""" % (a.backend, kT))
    centers = [a.start + a.spacing * j for j in range(a.nwin)]
    cfg = {"pair": [0, 1], "pbc": True, "windows": {"centers": centers}, "stiff": a.k_kT * kT, "block_steps": a.block_steps,
           "n_blocks": a.n_blocks, "equil_blocks": 100, "seed": 7, "rule": "metropolis", "ckpt_every": 100, "outdir": "run",
           "other_forces_file": "forces_V.dat", "log_energy": False, "seed_conf": "init.conf"}
    with open(os.path.join(a.outdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    # analytic per-window moments and the PMF F(d) = -ln p(d) (unbiased, with the d^2 Jacobian)
    d = np.linspace(xmin, xmax, 200001)
    Vl = np.interp(d, grid, V)
    ana = {"beta": 1 / kT, "windows": []}
    for c in centers:
        lp = 2 * np.log(d) - (Vl + 0.5 * a.k_kT * kT * (d - c) ** 2) / kT
        p = np.exp(lp - lp.max()); p /= p.sum()
        m = (p * d).sum()
        ana["windows"].append({"center": c, "mean": m, "var": (p * (d - m) ** 2).sum()})
    lp = 2 * np.log(d) - Vl / kT
    p = np.exp(lp - lp.max()); p /= p.sum()
    edges = np.linspace(3.0, 9.0, 31)
    pb, _ = np.histogram(d, bins=edges, weights=p)
    ana["edges"], ana["F_bins"] = edges.tolist(), (-np.log(pb)).tolist()
    # the same run for the C++ program: mpirun -n <nwin> oxDNA_umbrex input_umbrex
    with open(os.path.join(a.outdir, "input_umbrex"), "w") as f:
        f.write(open(os.path.join(a.outdir, "input")).read().replace("external_forces = 1\nexternal_forces_file = forces_V.dat\n", ""))
        f.write("""umbrex_pair = 0, 1
umbrex_pbc = true
umbrex_centers = %s
umbrex_stiff = %g
umbrex_block_steps = %d
umbrex_blocks = %d
umbrex_equil_blocks = 100
umbrex_seed = 7
umbrex_rule = metropolis
umbrex_ckpt_every = 100
umbrex_outdir = run_cpp
%sumbrex_log_energy = false
umbrex_seed_conf = init.conf
""" % (", ".join("%g" % c for c in centers), a.k_kT * kT, a.block_steps, a.n_blocks, "" if a.no_potential else "umbrex_other_forces_file = forces_V.dat\n"))
    with open(os.path.join(a.outdir, "analytic.json"), "w") as f:
        json.dump(ana, f)
    print("wrote", a.outdir, "windows", centers[0], "..", centers[-1], "z =", a.spacing * np.sqrt(a.k_kT))


if __name__ == "__main__":
    main()
