#!/usr/bin/env python3
"""
Replica-exchange umbrella sampling (window exchange) for oxDNA / oxRNA MD with oxpy. One rank per window.

    mpirun -n W python3 umbrella_rex.py input_file config.json            # mpi4py
    python3 umbrella_rex.py input_file config.json --comm local           # W processes on one node, no MPI needed
    python3 umbrella_rex.py input_file config.json --comm single          # one window only (smoke test)

The oxDNA `input_file` is an ordinary MD input (CPU or CUDA; `conf_file` is only used when no `seed_conf` is given in the
config). The restraint is a *symmetric* pair of `mutual_trap` forces on the two particles `pair` (see umbrex_core.py), created by
this script, whose `r0` (window centre) and `stiff` are changed from Python through the oxpy `MutualTrap` binding when
replicas exchange windows. config.json keys:

    pair            [p, q]                   particle indices whose distance is the CV
    pbc             true|false               minimum image convention for the CV and the trap (default true)
    windows         {"centers": [...]} or {"start":, "stop":, "step":}   centres in simulation units
    stiff           float or list            trap stiffness k (energy / su^2); U = 1/2 k (d - r0)^2
    block_steps     int                      MD steps between exchange attempts
    n_blocks        int                      total blocks (counting resumed ones)
    equil_blocks    int                      blocks without exchange at the beginning (default 0)
    seed            int                      exchange seed (shared by all ranks) and base of the MD seeds
    rule            "metropolis"             (test-only: "signflip", "always", "never")
    ckpt_every      int                      checkpoint period in blocks (default 20)
    outdir          path                     run directory (default "run")
    seed_conf       "path/conf_{rank}.dat"   starting configuration of the replica that starts in window `rank`
                    or {"pool": [...], "cvs": [...]}  (use make_pool_seeds.py to build the list)
    monitors        [{"name":, "type": "distance"|"mean_distance"|"pair_count", "pairs": [[i,j],..], ...}]
    cuda_devices    [dev per rank]           for backend = CUDA (several processes per GPU use MPS)
    log_energy      true|false               log the interaction energy per block (default true)

Outputs (in outdir): series_rank{r}.dat (block window phase cv <monitors> [energy]), assign.dat, swaps.dat, stats.json,
ckpt_rank{r}_{block}.{json,conf}. Restart: run the same command again (checkpoints are found automatically).
"""

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umbrex_core import (Windows, ExchangeDriver, LocalGroup, SingleComm, MPIComm, symmetric_mutual_trap_text, check_symmetric_traps)


def parse_temperature(text):
    """oxDNA temperature string -> simulation units (kT = T/3000 K)."""
    t = text.strip()
    if t.endswith(("K", "k")):
        return float(t[:-1]) / 3000.0
    if t.endswith(("C", "c")):
        return (float(t[:-1]) + 273.15) / 3000.0
    return float(t)


def build_windows(cfg, beta):
    w = cfg["windows"]
    if "centers" in w:
        centers = np.array(w["centers"], dtype=float)
    else:
        centers = np.arange(w["start"], w["stop"] + 0.5 * w["step"], w["step"])
    return Windows(centers, cfg["stiff"], beta)


def _minimg(d, L):
    return d - L * np.round(d / L)


class OxpyEngine:
    """Engine of the ExchangeDriver for one oxpy simulation (created lazily so that a restart can pass a checkpoint conf)."""

    def __init__(self, input_file, cfg, rank, size, outdir, seed_conf=None):
        import oxpy
        self.oxpy = oxpy
        self.input_file, self.cfg, self.rank, self.size = input_file, cfg, rank, size
        self.pair = tuple(int(i) for i in cfg["pair"])
        self.pbc = bool(cfg.get("pbc", True))
        self.workdir = os.path.join(outdir, "rank_%d" % rank)
        os.makedirs(self.workdir, exist_ok=True)
        self.window = None
        self.seed_conf = seed_conf
        self.load_conf = None
        self.manager = None
        self.monitors = cfg.get("monitors", [])
        self.log_energy = bool(cfg.get("log_energy", True))
        self.n_resumes = 0
        self.traps = []

    # -- life cycle -----------------------------------------------------------------------------------------
    def set_window(self, centre, stiff):
        self.window = (float(centre), float(stiff))
        if self.manager is not None:
            for t in self.traps:
                t.r0 = self.window[0]
                t.stiff = self.window[1]
                t.rate = 0.0
                t.stiff_rate = 0.0

    def load(self, path):
        self.load_conf = path
        self.n_resumes += 1
        if self.manager is not None:
            raise RuntimeError("load() must be called before the first run()")

    def _ensure(self):
        if self.manager is not None:
            return
        oxpy = self.oxpy
        inp = oxpy.InputFile()
        inp.init_from_filename(self.input_file)
        if self.window is None:
            raise RuntimeError("set_window() must be called before the first run()")
        c, k = self.window
        wd = self.workdir
        forces = symmetric_mutual_trap_text(self.pair[0], self.pair[1], k, c, pbc=self.pbc, group_name="umbrex", id_prefix="umbrex")
        check_symmetric_traps(forces)
        extra = self.cfg.get("other_forces_file")
        ftext = forces
        if extra:
            with open(extra) as f:
                ftext += "\n" + f.read()
        with open(os.path.join(wd, "forces.dat"), "w") as f:
            f.write(ftext)
        conf = self.load_conf if self.load_conf else self.seed_conf
        if conf:
            inp["conf_file"] = os.path.abspath(conf)
        inp["external_forces"] = "true"
        inp["external_forces_file"] = os.path.join(wd, "forces.dat")
        inp["energy_file"] = os.path.join(wd, "energy.dat")
        inp["trajectory_file"] = os.path.join(wd, "trajectory.dat")
        inp["lastconf_file"] = os.path.join(wd, "last_conf.dat")
        inp["log_file"] = os.path.join(wd, "log.dat")
        inp["seed"] = str(int(self.cfg.get("seed", 1)) * 100003 + self.rank * 1009 + self.n_resumes * 7919)
        inp["restart_step_counter"] = "true"
        devs = self.cfg.get("cuda_devices")
        if devs:
            inp["CUDA_device"] = str(devs[self.rank % len(devs)])
        self.manager = oxpy.OxpyManager(inp)
        ci = self.manager.config_info()
        self.ci = ci
        self.traps = [f for f in ci.forces if f.group_name == "umbrex"]
        if len(self.traps) != 2 or not all(hasattr(t, "r0") for t in self.traps):
            raise RuntimeError("expected two oxpy MutualTrap forces in group 'umbrex' (is oxpy built from the enh/umbrella-exchange branch?)")
        self.particles = ci.particles()
        self.box_L = np.array(ci.box_sides, dtype=float)
        self.T_sim = parse_temperature(inp["T"])

    def close(self):
        if self.manager is not None:
            del self.manager
            self.manager = None

    # -- driver interface -----------------------------------------------------------------------------------
    def run(self, n_steps):
        self._ensure()
        self.manager.run(int(n_steps), True)

    def _vec(self, i, j):
        d = np.asarray(self.particles[j].pos, dtype=float) - np.asarray(self.particles[i].pos, dtype=float)
        return _minimg(d, self.box_L) if self.pbc else d

    def _dist(self, i, j):
        # the trap uses box->get_abs_pos (position + unwrapping shift) without PBC, min_image with PBC: use the engine for the CV
        if self.pbc:
            return float(np.linalg.norm(self.ci.box.min_image(self.particles[i], self.particles[j])))
        a = self.ci.box.get_abs_pos(self.particles[j]) - self.ci.box.get_abs_pos(self.particles[i])
        return float(np.linalg.norm(a))

    def _base_site(self, i, offset=0.4):
        p = self.particles[i]
        return np.asarray(p.pos, dtype=float) + offset * self._a1(i)

    def _a1(self, i):
        # a1 is the first COLUMN of the orientation matrix (the engine uses orientationT.v1)
        return np.asarray(self.particles[i].orientation, dtype=float)[:, 0]

    def measure(self):
        self._ensure()
        out = {"cv": self._dist(*self.pair)}
        for m in self.monitors:
            t = m["type"]
            if t == "distance":
                out[m["name"]] = self._dist(*m["pairs"][0])
            elif t == "mean_distance":
                out[m["name"]] = float(np.mean([self._dist(i, j) for i, j in m["pairs"]]))
            elif t == "pair_count":
                cut, a1max, off = m.get("cutoff", 0.6), m.get("a1dot_max", -0.5), m.get("base_offset", 0.4)
                n = 0
                for i, j in m["pairs"]:
                    d = _minimg(self._base_site(j, off) - self._base_site(i, off), self.box_L)
                    a1a, a1b = self._a1(i), self._a1(j)
                    if np.linalg.norm(d) < cut and float(np.dot(a1a, a1b)) < a1max:
                        n += 1
                out[m["name"]] = float(n)
            else:
                raise ValueError("unknown monitor type %r" % t)
        if self.log_energy:
            out["energy"] = float(self.manager.system_energy())
        return out

    def extra_names(self):
        names = [m["name"] for m in self.monitors]
        return names + (["energy"] if self.log_energy else [])

    def save(self, path):
        self._ensure()
        self.manager.print_configuration(True)
        shutil.copyfile(os.path.join(self.workdir, "last_conf.dat"), path)


def seed_conf_for(cfg, rank):
    sc = cfg.get("seed_conf")
    if sc is None:
        return None
    if isinstance(sc, str):
        return sc.format(rank=rank)
    pool, cvs = sc["pool"], np.asarray(sc["cvs"], dtype=float)
    return pool[int(np.argmin(np.abs(cvs - build_windows(cfg, 1.0).centers[rank])))]


def run_rank(rank, comm, input_file, cfg):
    import oxpy
    outdir = cfg.get("outdir", "run")
    with oxpy.Context():
        engine = OxpyEngine(input_file, cfg, rank, comm.size, outdir, seed_conf=seed_conf_for(cfg, rank))
        tmp = oxpy.InputFile()
        tmp.init_from_filename(input_file)
        beta = 1.0 / parse_temperature(tmp["T"])
        windows = build_windows(cfg, beta)
        if len(windows) != comm.size:
            raise SystemExit("config has %d windows but %d ranks were started" % (len(windows), comm.size))
        drv = ExchangeDriver(comm, windows, engine, outdir, cfg["block_steps"], seed=cfg.get("seed", 1), rule=cfg.get("rule", "metropolis"),
                             equil_blocks=cfg.get("equil_blocks", 0), ckpt_every=cfg.get("ckpt_every", 20), extra_names=engine.extra_names())
        try:
            drv.run(cfg["n_blocks"], resume=True)
        finally:
            engine.close()


def _child(rank, group, input_file, cfg):
    comm = group.comm(rank)
    try:
        run_rank(rank, comm, input_file, cfg)
    except BaseException:
        import traceback
        traceback.print_exc()
        group._barrier.abort()
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_file")
    ap.add_argument("config")
    ap.add_argument("--comm", choices=["mpi", "local", "single"], default="mpi")
    ap.add_argument("--timeout", type=float, default=7200.0, help="seconds a rank waits for the others (local comm)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    input_file = os.path.abspath(args.input_file)
    if args.comm == "mpi":
        run_rank(MPIComm().rank, MPIComm(), input_file, cfg)
    elif args.comm == "single":
        run_rank(0, SingleComm(), input_file, cfg)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        n = len(build_windows(cfg, 1.0))
        group = LocalGroup(n, processes=True, timeout=args.timeout, ctx=ctx)
        procs = [ctx.Process(target=_child, args=(r, group, input_file, cfg)) for r in range(n)]
        [p.start() for p in procs]
        [p.join() for p in procs]
        bad = [i for i, p in enumerate(procs) if p.exitcode != 0]
        if bad:
            sys.exit("ranks failed: %s" % bad)


if __name__ == "__main__":
    main()
