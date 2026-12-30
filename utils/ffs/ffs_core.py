"""Engine-agnostic forward flux sampling (FFS) driver with error analysis.

Implements direct FFS in the form of Allen, Frenkel and ten Wolde (J. Chem. Phys. 124, 194111, 2006):

* flux Phi_{A,0}: number of *first* forward crossings of interface L0 after the last visit to state A, divided by the
  simulated time of the A-labelled trajectory (continuing trajectory, time spent after the crossing until the trajectory
  is back in A counts, time after a visit to B does not);
* stage probabilities P(L_{i+1}|L_i): trials started from uniformly chosen stored crossing configurations of L_i, success
  when L_{i+1} is reached before A;
* rate k_AB = Phi_{A,0} * prod_i P(L_{i+1}|L_i).

The module only talks to an ``Engine`` (see below). Engines exist for oxDNA (``oxdna_engine.py``) and for a lattice toy with an
exact solution (``toy_chain.py``). All stages are restartable: every finished trial or flux cycle is appended to a jsonl file
(with fsync) and a restarted run skips what is recorded. Seeds are a deterministic function of (base seed, replica, stage,
trial), so a restarted run gives the same trial set as an uninterrupted one.

Independent replicas (own flux walkers, own configuration pools) give the error of the final rate that does not rely on the
binomial assumption; the per-stage errors use a bootstrap over the *starting configurations* (trials from one configuration
are correlated), reported next to the plain binomial error.
"""
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


# --------------------------------------------------------------------------------------------------------------------
# engine interface
# --------------------------------------------------------------------------------------------------------------------
class RunResult:
    """Outcome of one engine run: ``event`` is the name of the stop condition that fired (None if max_steps was reached),
    ``steps`` the number of integration steps of this run, ``state`` an opaque engine state at the stop point,
    ``cpu_s`` wall time spent."""
    __slots__ = ("event", "steps", "state", "cpu_s")

    def __init__(self, event, steps, state, cpu_s=0.0):
        self.event = event
        self.steps = int(steps)
        self.state = state
        self.cpu_s = float(cpu_s)


class Engine:
    """Interface the driver needs. Conditions are evaluated after every step (not before the first one) and the run stops at
    the first step at which one of the requested ``stops`` holds. ``state`` objects are opaque; ``persist`` turns one into a
    JSON-serialisable durable handle (file path, coordinates) that ``run`` accepts again as ``state``."""

    def run(self, state, stops, seed, max_steps, refresh_velocities=True, tag=""):
        raise NotImplementedError

    def persist(self, state, key):
        raise NotImplementedError

    def release(self, state):
        """Drop a temporary state that is no longer needed (no-op for states that were persisted)."""


class Ladder:
    """Names of the stop conditions known to the engine: ``A`` and ``L0`` ... ``Ln`` (``Ln`` is the final state B)."""

    def __init__(self, n_interfaces, a_name="A"):
        if n_interfaces < 2:
            raise ValueError("need at least two interfaces (L0 and the final state)")
        self.A = a_name
        self.names = ["L%d" % i for i in range(n_interfaces)]

    @property
    def n_stages(self):
        return len(self.names) - 1

    @property
    def B(self):
        return self.names[-1]


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
_io_lock = threading.Lock()


def make_seed(*ints):
    """Deterministic 31-bit seed from integers."""
    return int(np.random.SeedSequence([int(i) & 0xFFFFFFFF for i in ints]).generate_state(1)[0] & 0x7FFFFFFF)


def append_jsonl(path, rec):
    with _io_lock:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path):
    recs = []
    if not os.path.exists(path):
        return recs
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                # a torn last line from a killed process: ignore it, the work is redone
                pass
    return recs


def _log(logf, msg):
    if logf is not None:
        logf(msg)


# --------------------------------------------------------------------------------------------------------------------
# flux
# --------------------------------------------------------------------------------------------------------------------
class StallError(RuntimeError):
    pass


def run_flux_walker(engine, ladder, start, rep, walker, n_cycles, workdir, seed0, warmup_steps, leg_steps,
                    max_total_steps, back_target=None, log=None, deadline=None):
    """One continuing trajectory. Each *cycle* is: forward leg from A until L0 is reached (crossing recorded and stored),
    back leg until A is reached again (or B, in which case the trajectory is rewound to the A configuration that started
    the cycle; the time up to the B hit counts, nothing after it). Returns the records of this walker.

    ``back_target`` (default: A) is the stop condition that ends the back leg. Passing the name of a condition "below L0"
    gives the deliberately wrong rule used as a negative control: every forward crossing of L0 is counted, also re-crossings
    without a visit to A in between."""
    back_target = back_target or ladder.A
    path = os.path.join(workdir, "flux_r%d_w%d.jsonl" % (rep, walker))
    recs = read_jsonl(path)
    cycles = [r for r in recs if r.get("type") == "cycle"]
    starts = [r for r in recs if r.get("type") == "start"]
    L0 = ladder.names[0]
    key = "rep%d/flux_w%d" % (rep, walker)
    if not starts:
        r = engine.run(start, [], make_seed(seed0, rep, walker, 1, 0), warmup_steps, True, key + "_warm")
        r0 = r
        r = engine.run(r0.state, [ladder.A], make_seed(seed0, rep, walker, 1, 1), leg_steps, True, key + "_toA")
        engine.release(r0.state)
        if r.event != ladder.A:
            raise StallError("walker %d/%d: could not reach A after warm-up (start configuration not in A?)" % (rep, walker))
        cont = engine.persist(r.state, key + "_cont_init")
        engine.release(r.state)
        append_jsonl(path, {"type": "start", "cont": cont, "warmup_steps": warmup_steps})
    else:
        cont = cycles[-1]["cont"] if cycles else starts[0]["cont"]
    k = len(cycles)
    total = sum(c["t_f"] + c["t_b"] for c in cycles)
    while k < n_cycles and total < max_total_steps:
        if deadline is not None and time.time() > deadline:
            break
        seed_base = (seed0, rep, walker, 2, k)
        t_f = 0
        cpu = 0.0
        state = cont
        leg = 0
        while True:
            r = engine.run(state, [L0], make_seed(*seed_base, leg), max(1, min(leg_steps, max_total_steps - total - t_f)), False, key + "_f")
            engine.release(state)
            t_f += r.steps
            cpu += r.cpu_s
            leg += 1
            state = r.state
            if r.event == L0:
                break
            if total + t_f >= max_total_steps:
                break
        if r.event != L0:
            # budget exhausted without a crossing: record the time (it counts) and stop
            append_jsonl(path, {"type": "tail", "t_f": t_f, "cpu": cpu})
            engine.release(r.state)
            total += t_f
            break
        cross = engine.persist(r.state, "%s_cross_%d" % (key, k))
        t_b = 0
        b_hit = False
        leg = 0
        while True:
            r2 = engine.run(state, [back_target, ladder.B], make_seed(*seed_base, 1000 + leg),
                            max(1, min(leg_steps, max_total_steps - total - t_f - t_b)), False, key + "_b")
            engine.release(state)
            t_b += r2.steps
            cpu += r2.cpu_s
            leg += 1
            state = r2.state
            if r2.event == back_target:
                break
            if r2.event == ladder.B:
                b_hit = True
                break
            if total + t_f + t_b >= max_total_steps:
                break
        if r2.event is None:
            engine.release(r2.state)
            append_jsonl(path, {"type": "cycle", "k": k, "t_f": t_f, "t_b": t_b, "cross": cross, "cont": cont,
                                "b_hit": False, "incomplete": True, "cpu": cpu})
            total += t_f + t_b
            k += 1
            break
        if not b_hit:
            cont = engine.persist(r2.state, "%s_cont_%d" % (key, k))
        engine.release(r2.state)
        rec = {"type": "cycle", "k": k, "t_f": t_f, "t_b": t_b, "cross": cross, "cont": cont, "b_hit": b_hit, "cpu": cpu}
        if back_target != ladder.A:
            rec["note"] = "back leg ends at %s, not A (wrong-rule negative control)" % back_target
        append_jsonl(path, rec)
        total += t_f + t_b
        k += 1
        _log(log, "flux r%d w%d: cycle %d done, t_f=%d t_b=%d" % (rep, walker, k, t_f, t_b))
    return read_jsonl(path)


def run_flux_restart(engine, ladder, start, rep, walker, n_cross, workdir, seed0, leg_steps, max_total_steps, log=None,
                     deadline=None):
    """Flux by independent restarts (the scheme of examples/OXPY_FFS): every crossing is the *first* arrival at L0 of a fresh
    run from ``start`` (a configuration in A). flux = 1 / mean(first-arrival time). This is the mean first-passage rate from
    ``start``, which equals the flux of the continuing scheme only if A is separated from L0 so that a crossing is a
    genuine excursion; it is kept here to reproduce that example."""
    path = os.path.join(workdir, "flux_r%d_w%d.jsonl" % (rep, walker))
    recs = read_jsonl(path)
    cycles = [r for r in recs if r.get("type") == "cycle"]
    key = "rep%d/flux_w%d" % (rep, walker)
    if not recs:
        r = engine.run(start, [ladder.A], make_seed(seed0, rep, walker, 4, 0), 1, True, key + "_chkA")
        engine.release(r.state)
        if r.event != ladder.A:
            raise StallError("restart flux: the start configuration is not in A")
        append_jsonl(path, {"type": "start", "mode": "restart"})
    k = len(cycles)
    total = sum(c["t_f"] for c in cycles)
    while k < n_cross and total < max_total_steps:
        if deadline is not None and time.time() > deadline:
            break
        t_f, cpu, leg, state = 0, 0.0, 0, start
        while True:
            r = engine.run(state, [ladder.names[0]], make_seed(seed0, rep, walker, 3, k, leg),
                           max(1, min(leg_steps, max_total_steps - total - t_f)), leg == 0, key + "_r")
            if leg > 0:
                engine.release(state)
            t_f += r.steps
            cpu += r.cpu_s
            leg += 1
            state = r.state
            if r.event == ladder.names[0] or total + t_f >= max_total_steps:
                break
        if r.event != ladder.names[0]:
            engine.release(r.state)
            append_jsonl(path, {"type": "tail", "t_f": t_f, "cpu": cpu})
            break
        cross = engine.persist(r.state, "%s_cross_%d" % (key, k))
        engine.release(r.state)
        append_jsonl(path, {"type": "cycle", "k": k, "t_f": t_f, "t_b": 0, "cross": cross, "cont": None, "b_hit": False,
                            "cpu": cpu, "mode": "restart"})
        total += t_f
        k += 1
        _log(log, "flux(restart) r%d w%d: crossing %d, t=%d" % (rep, walker, k, t_f))
    return read_jsonl(path)


def flux_estimate(walker_records):
    """walker_records: list (one per walker) of record lists. Returns flux per step with errors.

    * ``flux``: sum of crossings / sum of counted steps over all walkers;
    * ``se_walkers``: jackknife error over walkers (needs >= 3 walkers);
    * ``se_renewal``: error from the spread of the cycle durations (batch means of 10 cycles per walker), valid if cycles are
      independent renewal events;
    * ``flux_upper95``: 3 / T when no crossing was seen."""
    per = []
    for recs in walker_records:
        cyc = [r for r in recs if r.get("type") == "cycle" and not r.get("incomplete")]
        tail = sum(r["t_f"] for r in recs if r.get("type") == "tail")
        inc = sum(r["t_f"] + r["t_b"] for r in recs if r.get("type") == "cycle" and r.get("incomplete"))
        T = sum(c["t_f"] + c["t_b"] for c in cyc) + tail + inc
        per.append((len(cyc), T, cyc, sum(r.get("cpu", 0.0) for r in recs if "cpu" in r)))
    N = sum(p[0] for p in per)
    T = sum(p[1] for p in per)
    out = {"n_cross": N, "T_steps": T, "n_walkers": len(per), "cpu_s": sum(p[3] for p in per)}
    if T == 0:
        out.update(flux=float("nan"))
        return out
    out["flux"] = N / T
    out["b_hits"] = sum(1 for p in per for c in p[2] if c.get("b_hit"))
    if N == 0:
        out["flux_upper95"] = 3.0 / T
        out["se_walkers"] = out["se_renewal"] = float("nan")
        return out
    out["flux_per_walker"] = [p[0] / p[1] if p[1] else float("nan") for p in per]
    W = len(per)
    if W >= 3:
        # jackknife of the ratio estimator
        Ns = np.array([p[0] for p in per], float)
        Ts = np.array([p[1] for p in per], float)
        jk = np.array([(N - Ns[w]) / (T - Ts[w]) for w in range(W)])
        out["se_walkers"] = float(math.sqrt((W - 1) / W * np.sum((jk - jk.mean()) ** 2)))
    else:
        out["se_walkers"] = float("nan")
    # renewal / batch means over cycle durations
    bm_N, bm_T = [], []
    for p in per:
        cyc = p[2]
        nb = len(cyc) // 10
        for b in range(nb):
            seg = cyc[b * 10:(b + 1) * 10]
            bm_N.append(len(seg))
            bm_T.append(sum(c["t_f"] + c["t_b"] for c in seg))
    if len(bm_T) >= 5:
        bm_N = np.array(bm_N, float)
        bm_T = np.array(bm_T, float)
        f = bm_N.sum() / bm_T.sum()
        # delta method for the ratio of block sums
        resid = bm_N - f * bm_T
        nbk = len(bm_T)
        out["se_renewal"] = float(math.sqrt(nbk / (nbk - 1) * np.sum(resid ** 2)) / bm_T.sum())
    else:
        out["se_renewal"] = float("nan")
    return out


def flux_pool(walker_records):
    """Crossing configurations (handles) in a deterministic order (walker, cycle)."""
    pool = []
    for recs in walker_records:
        for r in recs:
            if r.get("type") == "cycle" and not r.get("incomplete"):
                pool.append(r["cross"])
    return pool


# --------------------------------------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------------------------------------
def run_stage(engine, ladder, i, pool, n_trials, rep, workdir, seed0, nthreads=1, max_steps=10**9, log=None,
              deadline=None, executor=None, refresh_velocities=False):
    """Stage i: trials from L_i to L_{i+1} (A is the failure state). Returns the list of trial records.
    By default a trial keeps the velocities of the stored crossing configuration (trials then differ through the thermostat noise
    of their seeds). ``refresh_velocities=True`` draws new ones, which is wrong for inertial dynamics: about half of the trials
    turn straight back and the stage probability is too low (measured against unbiased MD, PROTOCOL_ffs_addendum_rate.md)."""
    path = os.path.join(workdir, "stage_r%d_s%d.jsonl" % (rep, i))
    done = {r["t"] for r in read_jsonl(path)}
    stops = [ladder.names[i + 1], ladder.A]
    target = ladder.names[i + 1]
    todo = [t for t in range(n_trials) if t not in done]

    def trial(t):
        if deadline is not None and time.time() > deadline:
            return None
        rng = np.random.default_rng(make_seed(seed0, rep, i, t, 77))
        c = int(rng.integers(len(pool)))
        r = engine.run(pool[c], stops, make_seed(seed0, rep, i, t, 5), max_steps, refresh_velocities,
                       "rep%d/stage%d" % (rep, i))
        if r.event == target:
            outcome = "success"
            handle = engine.persist(r.state, "rep%d/stage%d_succ_%d" % (rep, i, t))
        elif r.event == ladder.A:
            outcome, handle = "fail", None
        else:
            outcome, handle = "timeout", None
        engine.release(r.state)
        append_jsonl(path, {"t": t, "c": c, "outcome": outcome, "steps": r.steps, "cpu": r.cpu_s, "handle": handle})
        return t

    own = executor is None
    ex = executor or ThreadPoolExecutor(max_workers=max(1, nthreads))
    try:
        list(ex.map(trial, todo))
    finally:
        if own:
            ex.shutdown()
    return read_jsonl(path)


def stage_trials_planned(trials, n_trials):
    """Trial records of the planned design: first record of every trial id t < n_trials (duplicates written by two runners of
    the same stage are identical because the seeds are deterministic; ids beyond the plan are ignored)."""
    seen = {}
    for r in trials:
        if r["t"] < n_trials and r["t"] not in seen:
            seen[r["t"]] = r
    return [seen[t] for t in sorted(seen)]


def stage_pool(trials):
    """Handles of the successes in trial order (the pool of the next stage)."""
    seen = {}
    for r in sorted(trials, key=lambda r: r["t"]):
        if r["outcome"] == "success" and r["t"] not in seen:
            seen[r["t"]] = r["handle"]
    return [seen[t] for t in sorted(seen)]


def stage_estimate(trials, n_pool, n_boot=2000, seed=0):
    """P = successes / trials with a binomial error and a bootstrap error over the starting configurations. Timeouts are
    counted as failures in ``P`` and as successes in ``P_upper``."""
    n = len(trials)
    s = sum(1 for r in trials if r["outcome"] == "success")
    to = sum(1 for r in trials if r["outcome"] == "timeout")
    out = {"n_trials": n, "n_success": s, "n_timeout": to, "steps": int(sum(r["steps"] for r in trials)),
           "cpu_s": float(sum(r.get("cpu", 0.0) for r in trials)), "n_pool": n_pool}
    if n == 0:
        out["P"] = float("nan")
        return out
    P = s / n
    out["P"] = P
    out["P_upper"] = (s + to) / n
    out["se_binom"] = math.sqrt(P * (1 - P) / n)
    nc = np.zeros(n_pool)
    sc = np.zeros(n_pool)
    for r in trials:
        nc[r["c"]] += 1
        sc[r["c"]] += r["outcome"] == "success"
    used = np.nonzero(nc)[0]
    out["n_confs_used"] = int(len(used))
    if len(used) >= 5:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(used), size=(n_boot, len(used)))
        N = nc[used][idx].sum(axis=1)
        S = sc[used][idx].sum(axis=1)
        Pb = S / N
        out["se_boot"] = float(Pb.std(ddof=1))
    else:
        out["se_boot"] = float("nan")
    out["P_per_conf_spread"] = float(np.std(sc[used] / nc[used])) if len(used) > 1 else float("nan")
    return out


def rate_from_parts(flux, stage_Ps, flux_se=None, stage_ses=None):
    """rate = flux * prod P with first-order error propagation (relative errors add in quadrature)."""
    if any((not math.isfinite(p)) for p in stage_Ps) or not math.isfinite(flux):
        return float("nan"), float("nan")
    rate = flux * float(np.prod(stage_Ps))
    if rate == 0:
        return 0.0, float("nan")
    rel2 = 0.0
    if flux_se is not None and math.isfinite(flux_se):
        rel2 += (flux_se / flux) ** 2
    if stage_ses is not None:
        for p, e in zip(stage_Ps, stage_ses):
            if math.isfinite(e) and p > 0:
                rel2 += (e / p) ** 2
    return rate, rate * math.sqrt(rel2)


def combine_replicas(rates):
    """Mean of independent replica rates with the t-distribution standard error, plus the geometric mean."""
    r = np.array([x for x in rates if math.isfinite(x) and x > 0], float)
    n = len(r)
    out = {"n_rep": n, "rates": [float(x) for x in rates]}
    if n == 0:
        return out
    out["mean"] = float(r.mean())
    out["geo_mean"] = float(np.exp(np.log(r).mean()))
    if n >= 2:
        out["se"] = float(r.std(ddof=1) / math.sqrt(n))
        out["rel_spread"] = float(r.std(ddof=1) / r.mean())
        out["log_sd"] = float(np.log(r).std(ddof=1))
    return out


# --------------------------------------------------------------------------------------------------------------------
# committor test
# --------------------------------------------------------------------------------------------------------------------
def run_committor(engine, ladder, pool, n_confs, n_shots, workdir, seed0, tag="committor", nthreads=1, max_steps=10**9,
                  deadline=None, executor=None):
    """Shoot ``n_shots`` trajectories (new seeds, refreshed velocities) from each of ``n_confs`` configurations drawn from
    ``pool`` until B (last interface) or A is reached. Returns per-configuration counts."""
    path = os.path.join(workdir, "%s.jsonl" % tag)
    done = {(r["c"], r["shot"]) for r in read_jsonl(path)}
    rng = np.random.default_rng(make_seed(seed0, 999, 1))
    sel = rng.choice(len(pool), size=min(n_confs, len(pool)), replace=False)
    tasks = [(int(c), s) for c in sel for s in range(n_shots) if (int(c), s) not in done]
    stops = [ladder.B, ladder.A]

    def shot(task):
        c, s = task
        if deadline is not None and time.time() > deadline:
            return None
        r = engine.run(pool[c], stops, make_seed(seed0, 999, c, s, 3), max_steps, True, tag)
        out = "B" if r.event == ladder.B else "A" if r.event == ladder.A else "timeout"
        engine.release(r.state)
        append_jsonl(path, {"c": c, "shot": s, "outcome": out, "steps": r.steps, "cpu": r.cpu_s})

    own = executor is None
    ex = executor or ThreadPoolExecutor(max_workers=max(1, nthreads))
    try:
        list(ex.map(shot, tasks))
    finally:
        if own:
            ex.shutdown()
    return read_jsonl(path)


def committor_analysis(shots, n_mc=20000, seed=0, min_shots=50):
    """Homogeneity test of the committor over configurations of one interface.

    If the coordinate is adequate, p_B is the same for every configuration of the interface (the committor is a function of the
    coordinate), so the numbers of B outcomes are binomial with a common p. The statistic is Pearson's chi-square of the
    per-configuration fractions around the pooled fraction; its null distribution is simulated (exact for small counts).
    ``coordinate_sufficient`` is False when the p-value is below 0.01 ("coordinate not sufficient"); with fewer than
    ``min_shots`` determined shots per configuration the verdict is 'insufficient data'."""
    by = {}
    for r in shots:
        if r["outcome"] in ("A", "B"):
            by.setdefault(r["c"], [0, 0])
            by[r["c"]][0 if r["outcome"] == "B" else 1] += 1
    confs = sorted(by)
    nB = np.array([by[c][0] for c in confs], float)
    n = np.array([by[c][0] + by[c][1] for c in confs], float)
    out = {"n_confs": len(confs), "shots_per_conf_min": int(n.min()) if len(n) else 0}
    if len(confs) < 5 or n.min() < min_shots:
        out["verdict"] = "insufficient data"
        return out
    p = nB.sum() / n.sum()
    out["p_mean"] = float(p)
    pc = nB / n
    out["p_per_conf"] = [float(x) for x in pc]
    out["frac_in_0.2_0.8"] = float(np.mean((pc >= 0.2) & (pc <= 0.8)))
    if p <= 0 or p >= 1:
        out["verdict"] = "degenerate (all shots end in one state)"
        out["p_value"] = float("nan")
        return out
    chi = float(np.sum(n * (pc - p) ** 2) / (p * (1 - p)))
    rng = np.random.default_rng(seed)
    sim = rng.binomial(n.astype(int)[None, :], p, size=(n_mc, len(n))) / n[None, :]
    null = np.sum(n[None, :] * (sim - p) ** 2, axis=1) / (p * (1 - p))
    pval = float((np.sum(null >= chi) + 1) / (n_mc + 1))
    out.update(chi2=chi, df=len(n) - 1, p_value=pval, coordinate_sufficient=bool(pval >= 0.01),
               verdict="coordinate sufficient (homogeneous committor)" if pval >= 0.01 else "coordinate not sufficient")
    return out
