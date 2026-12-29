"""
Core of replica-exchange umbrella sampling ("window exchange") for oxDNA/oxRNA, in pure numpy/stdlib.

Nothing in this module needs oxpy or MPI, so that every rule can be tested against analytic results
(see test_umbrex_core.py). The oxpy driver (umbrella_rex.py) only supplies an *engine* object.

Method
------
R replicas, W = R harmonic restraint windows on a scalar collective variable s (here: the distance of two
particles, restrained with a symmetric pair of `mutual_trap` forces),

    U_w(s) = 1/2 k_w (s - c_w)^2 ,

and the same unbiased Hamiltonian in every replica. Replicas keep their configuration and swap *parameters*
(centre and stiffness). A swap between the replica i in window a (CV s_i) and the replica j in window b (CV s_j)
is accepted with probability

    min(1, exp(-Delta)),    Delta = beta [U_a(s_j) + U_b(s_i) - U_a(s_i) - U_b(s_j)] .

It needs only the CVs, so every rank can evaluate it after one all-gather of a single float. All ranks then take the same decisions from a shared, stateless random
stream (seeded by (seed, block)), which makes the exchange stage deterministic, communication free and
restartable. Adjacent window pairs (w, w+1) are attempted with alternating parity (even pairs on even blocks,
odd pairs on odd blocks).
"""

import json
import math
import os
import shutil
import threading
import multiprocessing as mp

import numpy as np

RULES = ("metropolis", "signflip", "always", "never")


# ---------------------------------------------------------------------------------------------------------------
# windows and exchange rule
# ---------------------------------------------------------------------------------------------------------------
class Windows:
    """A set of harmonic windows U_w(s) = 0.5 k_w (s - c_w)^2 at inverse temperature beta (1/kT, simulation units)."""

    def __init__(self, centers, stiffs, beta):
        self.centers = np.asarray(centers, dtype=float).ravel()
        stiffs = np.asarray(stiffs, dtype=float).ravel()
        if stiffs.size == 1:
            stiffs = np.full(self.centers.shape, float(stiffs[0]))
        if stiffs.shape != self.centers.shape:
            raise ValueError("stiffs must be a scalar or have one entry per window")
        if np.any(stiffs <= 0.0):
            raise ValueError("all stiffnesses must be positive")
        if not (beta > 0.0):
            raise ValueError("beta must be positive")
        self.stiffs = stiffs
        self.beta = float(beta)

    def __len__(self):
        return self.centers.size

    def energy(self, w, s):
        """Bias energy U_w(s) (energy units, not divided by kT); w and s may be arrays."""
        w = np.asarray(w)
        return 0.5 * self.stiffs[w] * (np.asarray(s, dtype=float) - self.centers[w]) ** 2

    def delta(self, wa, wb, sa, sb):
        """Delta of a swap of the replica with CV sa in window wa and the replica with CV sb in window wb."""
        return self.beta * (self.energy(wa, sb) + self.energy(wb, sa) - self.energy(wa, sa) - self.energy(wb, sb))

    def energy_joint(self, w, d):
        """Joint restraint of several distances: U_w(d_1..d_m) = k_w sum_i (d_i - c_w)^2 / 2 (d: array with the distances on the last axis)."""
        d = np.asarray(d, dtype=float)
        return 0.5 * self.stiffs[w] * np.sum((d - self.centers[w]) ** 2, axis=-1)

    def delta_joint(self, wa, wb, da, db):
        return self.beta * (self.energy_joint(wa, db) + self.energy_joint(wb, da) - self.energy_joint(wa, da) - self.energy_joint(wb, db))

    def to_dict(self):
        return {"centers": self.centers.tolist(), "stiffs": self.stiffs.tolist(), "beta": self.beta}

    @classmethod
    def from_dict(cls, d):
        return cls(d["centers"], d["stiffs"], d["beta"])


def accept_probability(delta, rule="metropolis"):
    """Swap acceptance probability. 'signflip' (exp(+Delta)) is the deliberately wrong rule of the negative controls."""
    if rule == "metropolis":
        return 1.0 if delta <= 0.0 else math.exp(-delta)
    if rule == "signflip":
        return 1.0 if delta >= 0.0 else math.exp(delta)
    if rule == "always":
        return 1.0
    if rule == "never":
        return 0.0
    raise ValueError("unknown exchange rule %r (known: %s)" % (rule, ", ".join(RULES)))


def window_pairs(n_windows, block):
    """Adjacent window pairs (w, w+1) attempted at this block (alternating parity, block counts from 1)."""
    return [(w, w + 1) for w in range(block % 2, n_windows - 1, 2)]


class ExchangeStats:
    """Swap statistics, identical on every rank (all ranks take the same decisions)."""

    def __init__(self, n_windows, n_replicas=None):
        n_replicas = n_windows if n_replicas is None else n_replicas
        npairs = max(n_windows - 1, 0)
        self.attempts = np.zeros(npairs, dtype=np.int64)
        self.accepts = np.zeros(npairs, dtype=np.int64)
        self.sum_exp_neg_delta = np.zeros(npairs)  # <exp(-Delta)> = 1 in equilibrium (swap identity)
        self.sum_exp_neg_delta2 = np.zeros(npairs)
        self.sum_accept_prob = np.zeros(npairs)
        # round trips in window space: last end visited (0 none, 1 bottom, 2 top), half trips and full trips per replica
        self.last_end = np.zeros(n_replicas, dtype=np.int64)
        self.end_to_end = np.zeros(n_replicas, dtype=np.int64)   # bottom->top or top->bottom traversals
        self.round_trips = np.zeros(n_replicas, dtype=np.int64)  # bottom->top->bottom or top->bottom->top, counted as 2 traversals each
        self.n_windows = n_windows

    def record_pair(self, w, delta, p_acc, accepted):
        self.attempts[w] += 1
        self.accepts[w] += int(accepted)
        e = math.exp(-delta) if delta > -700.0 else float("inf")
        self.sum_exp_neg_delta[w] += e
        self.sum_exp_neg_delta2[w] += e * e
        self.sum_accept_prob[w] += p_acc

    def update_ends(self, assign):
        top = self.n_windows - 1
        for r, w in enumerate(assign):
            end = 1 if w == 0 else (2 if w == top else 0)
            if end and end != self.last_end[r]:
                if self.last_end[r]:
                    self.end_to_end[r] += 1
                self.last_end[r] = end
        self.round_trips = self.end_to_end // 2

    def acceptance(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.accepts / np.where(self.attempts > 0, self.attempts, np.nan)

    def to_dict(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        st = cls(d["n_windows"], len(d["last_end"]))
        for k, v in d.items():
            cur = getattr(st, k)
            setattr(st, k, np.array(v, dtype=cur.dtype) if isinstance(cur, np.ndarray) else v)
        return st


def exchange_step(windows, assign, cvs, block, seed, rule="metropolis", stats=None, active=True):
    """
    One exchange stage.

    assign[r] is the window of replica r, cvs[r] the CV of replica r measured now. Returns (new_assign, swaps)
    where swaps is a list of dicts (pair, replicas, delta, p_acc, accepted). With active=False nothing is
    swapped (used for the independent equilibration stage) and no pair is recorded.
    The decisions depend only on (windows, assign, cvs, block, seed): every rank gets the same answer.
    """
    assign = np.array(assign, dtype=np.int64).copy()
    cvs = np.asarray(cvs, dtype=float)
    joint = cvs.ndim == 2          # (replicas, m): joint restraint of m distances
    n_win = len(windows)
    if assign.shape != cvs.shape[:1]:
        raise ValueError("assign and cvs must have the same number of replicas")
    if sorted(assign.tolist()) != list(range(n_win)):
        raise ValueError("assign must be a permutation of the windows (one replica per window)")
    swaps = []
    if not active:
        return assign, swaps
    rep_in_win = np.empty(n_win, dtype=np.int64)
    rep_in_win[assign] = np.arange(assign.size)
    pairs = window_pairs(n_win, block)
    rng = np.random.default_rng([int(seed), 7919, int(block)])
    u = rng.random(len(pairs))
    for (wa, wb), ui in zip(pairs, u):
        i, j = rep_in_win[wa], rep_in_win[wb]
        d = float(windows.delta_joint(wa, wb, cvs[i], cvs[j]) if joint else windows.delta(wa, wb, cvs[i], cvs[j]))
        p = accept_probability(d, rule)
        ok = bool(ui < p)
        if stats is not None:
            stats.record_pair(wa, d, p, ok)
        if ok:
            assign[i], assign[j] = wb, wa
            rep_in_win[wa], rep_in_win[wb] = j, i
        swaps.append({"pair": (wa, wb), "replicas": (int(i), int(j)), "delta": d, "p": p, "accepted": ok})
    if stats is not None:
        stats.update_ends(assign)
    return assign, swaps


# ---------------------------------------------------------------------------------------------------------------
# symmetric mutual traps (a one-sided trap is wrong in MC/VMMC and non-conservative in MD)
# ---------------------------------------------------------------------------------------------------------------
def symmetric_mutual_trap_text(p, q, stiff, r0, pbc=True, group_name="umbrex", id_prefix=None):
    """
    External-force text for a restraint of the distance of particles p and q: always TWO mutual_trap entries,
    (p towards q) and (q towards p), with identical stiff and r0 (RECON 2.3 S1). The ids are `<prefix>_a`, `<prefix>_b`.
    """
    p, q = int(p), int(q)
    if p == q:
        raise ValueError("a distance restraint needs two different particles")
    if not (stiff > 0.0) or r0 < 0.0:
        raise ValueError("stiff must be positive and r0 non-negative")
    prefix = id_prefix if id_prefix is not None else "umb_%d_%d" % (min(p, q), max(p, q))
    out = []
    for tag, a, b in (("a", p, q), ("b", q, p)):
        out.append("{\n\ttype = mutual_trap\n\tgroup_name = %s\n\tid = %s_%s\n\tparticle = %d\n\tref_particle = %d\n"
                   "\tstiff = %.12g\n\tr0 = %.12g\n\tPBC = %d\n\trate = 0\n\tstiff_rate = 0\n}\n" % (group_name, prefix, tag, a, b, stiff, r0, 1 if pbc else 0))
    return "\n".join(out)


def parse_force_blocks(text):
    """Parse the old '{ key = value }' external-force format into a list of dicts (no JSON support)."""
    blocks, cur = [], None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "{":
            cur = {}
        elif line == "}":
            if cur is not None:
                blocks.append(cur)
            cur = None
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return blocks


def check_symmetric_traps(text, rtol=1e-9):
    """
    Raise ValueError if the force text has a mutual_trap whose mirror (particle<->ref_particle, same stiff, r0, PBC,
    rate, stiff_rate) is missing. Returns the list of (p, q, stiff, r0) pairs found.
    """
    entries = [b for b in parse_force_blocks(text) if b.get("type") == "mutual_trap"]

    def key(b, mirror=False):
        p, q = b["particle"], b["ref_particle"]
        if mirror:
            p, q = q, p
        return (p, q, float(b["stiff"]), float(b["r0"]), int(b.get("PBC", 0)), float(b.get("rate", 0)), float(b.get("stiff_rate", 0)))

    pool = [key(b) for b in entries]
    pairs = []
    for b in entries:
        k = key(b, mirror=True)
        match = [x for x in pool if x[:2] == k[:2] and x[4] == k[4] and all(math.isclose(x[i], k[i], rel_tol=rtol, abs_tol=1e-12) for i in (2, 3, 5, 6))]
        if not match:
            raise ValueError("one-sided mutual_trap (particle %s -> ref_particle %s): the mirror entry with the same stiff/r0/PBC/rate is missing" % (b["particle"], b["ref_particle"]))
        if int(b["particle"]) < int(b["ref_particle"]):
            pairs.append((int(b["particle"]), int(b["ref_particle"]), float(b["stiff"]), float(b["r0"])))
    return pairs


# ---------------------------------------------------------------------------------------------------------------
# communication back ends: one rank per replica
# ---------------------------------------------------------------------------------------------------------------
class SingleComm:
    rank, size = 0, 1

    def allgather(self, values):
        return np.asarray(values, dtype=float).reshape(1, -1)

    def barrier(self):
        pass

    def abort(self, code=1):
        raise SystemExit(code)


class MPIComm:
    """mpi4py back end (same pattern as examples/OXPY_REMD)."""

    def __init__(self):
        from mpi4py import MPI  # imported lazily: not needed for the tests
        self._comm = MPI.COMM_WORLD
        self.rank, self.size = self._comm.Get_rank(), self._comm.Get_size()

    def allgather(self, values):
        return np.array(self._comm.allgather([float(v) for v in values]), dtype=float)

    def barrier(self):
        self._comm.Barrier()

    def abort(self, code=1):
        self._comm.Abort(code)


class LocalGroup:
    """
    Shared-memory group for `size` ranks that live in threads (tests) or processes (production on one node, no MPI needed).
    Create it in the parent, hand `group.comm(rank)` to each rank.
    """

    def __init__(self, size, width=8, processes=False, timeout=None, ctx=None):
        self.size, self.width, self.timeout = size, width, timeout
        if processes:
            ctx = ctx or mp
            self._barrier = ctx.Barrier(size)
            self._buf = ctx.Array("d", size * width, lock=False)
        else:
            self._barrier = threading.Barrier(size)
            self._buf = [0.0] * (size * width)

    def comm(self, rank):
        return _LocalComm(self, rank)


class _LocalComm:
    def __init__(self, group, rank):
        self._g, self.rank, self.size = group, rank, group.size

    def allgather(self, values):
        g = self._g
        v = [float(x) for x in values]
        if len(v) > g.width:
            raise ValueError("LocalGroup width %d too small for %d values" % (g.width, len(v)))
        v = v + [0.0] * (g.width - len(v))
        for i, x in enumerate(v):
            g._buf[self.rank * g.width + i] = x
        g._barrier.wait(g.timeout)
        out = np.array(g._buf[:], dtype=float).reshape(g.size, g.width)[:, :len(values)].copy()
        g._barrier.wait(g.timeout)
        return out

    def barrier(self):
        self._g._barrier.wait(self._g.timeout)

    def abort(self, code=1):
        self._g._barrier.abort()
        raise SystemExit(code)


# ---------------------------------------------------------------------------------------------------------------
# restartable exchange driver (engine independent)
# ---------------------------------------------------------------------------------------------------------------
class ExchangeDriver:
    """
    One instance per rank. `engine` provides

        engine.run(n_steps)                     advance the replica
        engine.measure() -> dict                at least {"cv": float}; extra scalars are logged as columns
        engine.set_window(centre, stiff)        install the restraint of a window
        engine.save(path)                       write a restart configuration to `path`
        engine.load(path)                       (called before the first block on restart) restore it

    Files in `outdir` (per rank r): series_rank{r}.dat (block window phase cv extras..., window = window the CV was
    sampled in), ckpt_rank{r}_{block}.json/.conf. Rank 0 additionally writes assign.dat (assignment after each
    block's exchange), swaps.dat (every attempted pair) and stats.json.
    """

    def __init__(self, comm, windows, engine, outdir, steps_per_block, seed=1, rule="metropolis",
                 equil_blocks=0, ckpt_every=50, keep_ckpt=3, extra_names=(), flush_every=1):
        self.comm, self.windows, self.engine = comm, windows, engine
        if comm.size != len(windows):
            raise ValueError("one rank per window is required (ranks=%d, windows=%d)" % (comm.size, len(windows)))
        self.outdir, self.steps = outdir, int(steps_per_block)
        self.seed, self.rule = int(seed), rule
        self.equil_blocks, self.ckpt_every, self.keep_ckpt = int(equil_blocks), int(ckpt_every), int(keep_ckpt)
        self.extra_names = list(extra_names)
        self.rank = comm.rank
        self.block = 0
        self.assign = np.arange(comm.size)
        self.stats = ExchangeStats(len(windows), comm.size)
        os.makedirs(outdir, exist_ok=True)
        self._series_path = os.path.join(outdir, "series_rank%d.dat" % self.rank)
        self._flush_every = flush_every

    # -- files ------------------------------------------------------------------------------------------------
    def _ckpt_stem(self, block):
        return os.path.join(self.outdir, "ckpt_rank%d_%d" % (self.rank, block))

    def _list_ckpts(self):
        blocks = []
        prefix = "ckpt_rank%d_" % self.rank
        for f in os.listdir(self.outdir):
            if f.startswith(prefix) and f.endswith(".json"):
                try:
                    blocks.append(int(f[len(prefix):-5]))
                except ValueError:
                    pass
        return sorted(blocks)

    def _write_ckpt(self):
        stem = self._ckpt_stem(self.block)
        self.engine.save(stem + ".conf.tmp")
        os.replace(stem + ".conf.tmp", stem + ".conf")
        state = {"block": self.block, "assign": self.assign.tolist(), "stats": self.stats.to_dict(),
                 "windows": self.windows.to_dict(), "seed": self.seed, "rule": self.rule, "equil_blocks": self.equil_blocks}
        with open(stem + ".json.tmp", "w") as f:
            json.dump(state, f)
        os.replace(stem + ".json.tmp", stem + ".json")
        for b in self._list_ckpts()[:-self.keep_ckpt]:
            for ext in (".json", ".conf"):
                try:
                    os.remove(self._ckpt_stem(b) + ext)
                except OSError:
                    pass

    def _truncate_series(self, block):
        if not os.path.exists(self._series_path):
            return
        keep = []
        with open(self._series_path) as f:
            for line in f:
                if line.startswith("#"):
                    keep.append(line)
                else:
                    if int(line.split(None, 1)[0]) <= block:
                        keep.append(line)
        with open(self._series_path, "w") as f:
            f.writelines(keep)

    def _truncate_rank0(self, block):
        for name, col in (("assign.dat", 0), ("swaps.dat", 0)):
            path = os.path.join(self.outdir, name)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                lines = [l for l in f if l.startswith("#") or int(l.split(None, 1)[0]) <= block]
            with open(path, "w") as f:
                f.writelines(lines)

    # -- restart ---------------------------------------------------------------------------------------------
    def resume(self):
        """Resume from the newest checkpoint block that every rank has. Returns the block resumed from (0 = fresh)."""
        mine = self._list_ckpts()[-self.keep_ckpt:]
        width = max(self.keep_ckpt, 1)
        padded = mine + [-1.0] * (width - len(mine))
        allb = self.comm.allgather([float(b) for b in padded])
        common = None
        for row in allb:
            s = set(int(b) for b in row if b >= 0)
            common = s if common is None else (common & s)
        if not common:
            return 0
        block = max(common)
        with open(self._ckpt_stem(block) + ".json") as f:
            st = json.load(f)
        if st["windows"] != self.windows.to_dict() or st["seed"] != self.seed or st["rule"] != self.rule:
            raise RuntimeError("checkpoint was written with different windows/seed/rule: refusing to resume")
        self.block = block
        self.assign = np.array(st["assign"], dtype=np.int64)
        self.stats = ExchangeStats.from_dict(st["stats"])
        self.engine.load(self._ckpt_stem(block) + ".conf")
        w = int(self.assign[self.rank])
        self.engine.set_window(self.windows.centers[w], self.windows.stiffs[w])
        self._truncate_series(block)
        if self.rank == 0:
            self._truncate_rank0(block)
        return block

    # -- main loop -------------------------------------------------------------------------------------------
    def _open(self):
        fresh = not os.path.exists(self._series_path) or os.path.getsize(self._series_path) == 0
        self._sf = open(self._series_path, "a")
        if fresh:
            self._sf.write("# block window phase cv %s\n" % " ".join(self.extra_names))
        if self.rank == 0:
            self._af = open(os.path.join(self.outdir, "assign.dat"), "a")
            self._wf = open(os.path.join(self.outdir, "swaps.dat"), "a")
            if self._af.tell() == 0:
                self._af.write("# block assign[replica]=window\n")
                self._wf.write("# block window_a window_b replica_a replica_b delta p_accept accepted\n")

    def run(self, n_blocks, resume=True):
        """Run until `n_blocks` blocks (in total, counting resumed ones) have been completed."""
        b0 = self.resume() if resume else 0
        if b0 == 0:
            w = int(self.assign[self.rank])
            self.engine.set_window(self.windows.centers[w], self.windows.stiffs[w])
            self._truncate_series(0)  # a fresh start never appends to the files of an earlier, uncheckpointed run
            if self.rank == 0:
                self._truncate_rank0(0)
        self._open()
        try:
            while self.block < n_blocks:
                self.block += 1
                b = self.block
                self.engine.run(self.steps)
                m = self.engine.measure()
                cv = float(m["cv"])
                phase = 0 if b <= self.equil_blocks else 1
                w_now = int(self.assign[self.rank])
                self._sf.write("%d %d %d %.10g %s\n" % (b, w_now, phase, cv, " ".join("%.10g" % m[n] for n in self.extra_names)))
                gathered = self.comm.allgather([cv])[:, 0]
                new_assign, swaps = exchange_step(self.windows, self.assign, gathered, b, self.seed, self.rule,
                                                  self.stats, active=(phase == 1))
                self.assign = new_assign
                w_new = int(self.assign[self.rank])
                if w_new != w_now:
                    self.engine.set_window(self.windows.centers[w_new], self.windows.stiffs[w_new])
                if self.rank == 0:
                    self._af.write("%d %s\n" % (b, " ".join(str(int(x)) for x in self.assign)))
                    for s in swaps:
                        self._wf.write("%d %d %d %d %d %.8g %.8g %d\n" % (b, s["pair"][0], s["pair"][1], s["replicas"][0], s["replicas"][1], s["delta"], s["p"], int(s["accepted"])))
                if b % self._flush_every == 0:
                    for fh in self._handles():
                        fh.flush()
                if self.ckpt_every > 0 and b % self.ckpt_every == 0:
                    self._write_ckpt()
            if self.ckpt_every > 0 and self.block % self.ckpt_every != 0:
                self._write_ckpt()
        finally:
            for fh in self._handles():
                fh.close()
            if self.rank == 0:
                with open(os.path.join(self.outdir, "stats.json"), "w") as f:
                    json.dump({"block": self.block, "stats": self.stats.to_dict(), "acceptance": np.nan_to_num(self.stats.acceptance(), nan=-1.0).tolist(),
                               "windows": self.windows.to_dict(), "seed": self.seed, "rule": self.rule, "equil_blocks": self.equil_blocks}, f)
        return self.block

    def _handles(self):
        hs = [self._sf]
        if self.rank == 0:
            hs += [self._af, self._wf]
        return hs


# ---------------------------------------------------------------------------------------------------------------
# toy engine with an analytic answer (used by the tests and as a cheap model of the exchange stage)
# ---------------------------------------------------------------------------------------------------------------
class ToyEngine:
    """
    Metropolis sampler of one scalar s in U(s) = beta*[F(s) + restraint]; `F(s)` is the free-energy profile in
    units of kT times ... here: F in energy units. RNG is stateless per (seed, rank, block) so restarts are bit-exact.
    """

    def __init__(self, rank, F, beta, seed=0, step=0.3, s0=0.0, substeps=20):
        self.rank, self.F, self.beta, self.seed, self.step_size = rank, F, beta, int(seed), step
        self.s, self.substeps = float(s0), int(substeps)
        self.c, self.k = 0.0, 1.0
        self.blocks_run = 0

    def set_window(self, c, k):
        self.c, self.k = float(c), float(k)

    def run(self, n_steps):
        self.blocks_run += 1
        rng = np.random.default_rng([self.seed, 31, self.rank, self.blocks_run])
        s = self.s
        U = lambda x: self.F(x) + 0.5 * self.k * (x - self.c) ** 2
        u0 = U(s)
        n = int(n_steps)
        props = rng.normal(0.0, self.step_size, n)
        us = rng.random(n)
        for i in range(n):
            s1 = s + props[i]
            u1 = U(s1)
            d = self.beta * (u1 - u0)
            if d <= 0.0 or us[i] < math.exp(-d):
                s, u0 = s1, u1
        self.s = s

    def measure(self):
        return {"cv": self.s}

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"s": self.s, "blocks_run": self.blocks_run}, f)

    def load(self, path):
        with open(path) as f:
            d = json.load(f)
        self.s, self.blocks_run = d["s"], d["blocks_run"]


def run_toy_group(outdir, windows, F, n_blocks, steps_per_block=20, seed=1, rule="metropolis", exchange=True,
                  equil_blocks=0, ckpt_every=0, step=0.3, s_init=None, resume=False, stop_after=None):
    """
    Run all replicas of the toy in threads and return the per-replica series. With exchange=False the rule 'never'
    is used, i.e. independent windows (the cross-check of the tests).
    """
    n = len(windows)
    group = LocalGroup(n, processes=False)
    drivers, errors = [], []
    target = n_blocks if stop_after is None else stop_after

    def worker(r):
        try:
            eng = ToyEngine(r, F, windows.beta, seed=seed, step=step, s0=(windows.centers[r] if s_init is None else s_init[r]))
            drv = ExchangeDriver(group.comm(r), windows, eng, outdir, steps_per_block, seed=seed,
                                 rule=(rule if exchange else "never"), equil_blocks=equil_blocks, ckpt_every=ckpt_every)
            drv.run(target, resume=resume)
            drivers.append(drv)
        except BaseException as e:  # pragma: no cover - surfaced below
            errors.append(e)
            group._barrier.abort()

    ths = [threading.Thread(target=worker, args=(r,)) for r in range(n)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    if errors:
        raise errors[0]
    return drivers


def read_series(outdir, n_replicas):
    """Read all series_rank*.dat of a run into {'block','window','phase','cv', extras...} arrays of shape (R, n_blocks)."""
    cols = None
    data = []
    for r in range(n_replicas):
        path = os.path.join(outdir, "series_rank%d.dat" % r)
        with open(path) as f:
            header = f.readline().lstrip("# ").split()
        arr = np.loadtxt(path, ndmin=2)
        cols = header
        data.append(arr)
    n = min(a.shape[0] for a in data)
    out = {c: np.stack([a[:n, i] for a in data]) for i, c in enumerate(cols)}
    for c in ("block", "window", "phase"):
        out[c] = out[c].astype(int)
    return out
