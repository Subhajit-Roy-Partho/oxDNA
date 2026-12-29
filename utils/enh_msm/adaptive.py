"""Adaptive sampling driver: repeated rounds of many short runs started from states chosen by
a least-counts / inverse-count rule (Bowman, Ensign, Pande 2010), with a pluggable runner.

A *runner* is any object with ``run(starts, seeds, round_id) -> list[RunResult]`` where ``starts``
are opaque start references (a feature vector for synthetic simulators, a ``FrameRef`` for oxDNA).
Every ``RunResult`` carries the feature trajectory (n_frames, d) and one start reference per
frame, so that every visited frame can seed a later run.

Strategies (``select_starts``):
  least_counts    greedy: repeatedly the state with the fewest frames (virtual +1 per pick)
  inverse_counts  state drawn with probability proportional to 1 / frames
  uniform_states  state drawn uniformly among the populated states
  population      state drawn proportionally to its frames (= restart from a random frame)
  initial         always the initial start references, cycled (the non-adaptive baseline)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .counts import state_counts
from .discretize import KMeansDiscretizer
from .estimate import MSM

STRATEGIES = ("least_counts", "inverse_counts", "uniform_states", "population", "initial")


@dataclass
class RunResult:
    features: np.ndarray                 # (n_frames, d)
    refs: list                           # start reference of every frame (len n_frames)
    meta: dict = field(default_factory=dict)  # seed, steps, wall, start_state, dir, ...


def select_starts(strategy: str, counts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """State indices for ``n`` new runs.  ``counts`` = frames per state (0 = not available)."""
    counts = np.asarray(counts, dtype=float)
    avail = np.where(counts > 0)[0]
    if len(avail) == 0:
        raise ValueError("no populated state to start from")
    if strategy == "least_counts":
        virt = counts[avail].copy()
        out = []
        for _ in range(n):
            m = virt.min()
            cand = np.where(virt == m)[0]
            j = rng.choice(cand)
            out.append(avail[j])
            virt[j] += 1.0
        return np.array(out)
    if strategy == "inverse_counts":
        p = 1.0 / counts[avail]
        return rng.choice(avail, size=n, p=p / p.sum())
    if strategy == "uniform_states":
        return rng.choice(avail, size=n)
    if strategy == "population":
        p = counts[avail]
        return rng.choice(avail, size=n, p=p / p.sum())
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


# --------------------------------------------------------------------------- runners
class FunctionRunner:
    """Runner for a synthetic simulator ``fn(x0, n_steps, rng) -> (n_frames, d)`` array
    (frame 0 = ``x0``).  The start reference of a frame is the frame itself."""

    def __init__(self, fn, n_steps: int):
        self.fn = fn
        self.n_steps = n_steps

    def run(self, starts, seeds, round_id=0):
        out = []
        for x0, s in zip(starts, seeds):
            rng = np.random.default_rng(int(s))
            f = np.atleast_2d(np.asarray(self.fn(np.asarray(x0, float), self.n_steps, rng), float))
            out.append(RunResult(f, [row.copy() for row in f], dict(seed=int(s), steps=self.n_steps)))
        return out


class OxDNARunner:
    """Run short oxDNA simulations as local subprocesses (``nice``d, thread pool).

    Parameters
    ----------
    binary : path to the ``oxDNA`` executable (CPU or CUDA build)
    template : text of an oxDNA input file containing the placeholders ``@SEED@``, ``@CONF@``
        (start configuration written by the runner), ``@STEPS@`` and optionally others given in
        ``extra``; all relative paths in it are relative to the run directory
    workdir : parent directory; runs go to ``workdir/r<round>/run<k>_<seed>/``
    feature_fn : ``feature_fn(run_dir: Path, start_ref) -> RunResult-like (features, refs)``:
        reads the outputs of the finished run and returns the features and per-frame start refs
    start_writer : ``start_writer(start_ref, path)`` writes the start configuration file
        (default: ``start_ref.load()`` + ``write_conf``)
    files : files copied into every run directory (e.g. the topology)
    n_workers : concurrent processes (keep within the host rules)
    keep : keep run directories (default True); otherwise delete all but the trajectories
    """

    def __init__(self, binary, template: str, workdir, feature_fn, steps: int, files=(), extra=None,
                 n_workers: int = 4, nice: int = 19, timeout: float | None = None, start_writer=None,
                 input_name: str = "input", env=None):
        self.binary = str(binary)
        self.template = template
        self.workdir = Path(workdir)
        self.feature_fn = feature_fn
        self.steps = int(steps)
        self.files = [Path(f) for f in files]
        self.extra = dict(extra or {})
        self.n_workers = n_workers
        self.nice = nice
        self.timeout = timeout
        self.start_writer = start_writer
        self.input_name = input_name
        self.env = env
        for key in ("@SEED@", "@CONF@", "@STEPS@"):
            if key not in template:
                raise ValueError(f"template lacks the placeholder {key}")

    def _one(self, k, start, seed, round_id):
        d = self.workdir / f"r{round_id:04d}" / f"run{k:05d}_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        for f in self.files:
            shutil.copy(f, d / f.name)
        conf = d / "start.conf"
        if self.start_writer is not None:
            self.start_writer(start, conf)
        else:
            from .oxdna_io import write_conf
            write_conf(conf, start.load())
        text = (self.template.replace("@SEED@", str(seed)).replace("@CONF@", "start.conf")
                .replace("@STEPS@", str(self.steps)))
        for key, val in self.extra.items():
            text = text.replace(f"@{key}@", str(val))
        if "@" in text and any(tok.startswith("@") and tok.endswith("@") for tok in text.split()):
            raise ValueError("unreplaced placeholder left in the input template")
        (d / self.input_name).write_text(text)
        cmd = (["nice", "-n", str(self.nice)] if self.nice else []) + [self.binary, self.input_name]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=self.timeout, env=self.env)
        wall = time.time() - t0
        (d / "stdout.txt").write_text(p.stdout + "\n--stderr--\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"oxDNA failed in {d} (exit {p.returncode}): {p.stderr[-400:]}")
        res = self.feature_fn(d, start)
        feats, refs = (res.features, res.refs) if isinstance(res, RunResult) else res
        return RunResult(np.asarray(feats, float), list(refs), dict(seed=seed, steps=self.steps, wall=wall, dir=str(d)))

    def run(self, starts, seeds, round_id=0):
        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            futs = [ex.submit(self._one, k, s, int(sd), round_id) for k, (s, sd) in enumerate(zip(starts, seeds))]
            return [f.result() for f in futs]


class OxpyRunner(OxDNARunner):
    """Same interface as ``OxDNARunner`` but runs the simulation in-process through ``oxpy``.

    UNTESTED in this repository's CI and on the lane hosts (oxpy could not be built there); the
    code path only differs in the launch step.  Runs are executed sequentially because oxpy
    contexts live in one process.
    """

    def _one(self, k, start, seed, round_id):  # pragma: no cover - needs oxpy
        import oxpy  # noqa: lazy import
        d = self.workdir / f"r{round_id:04d}" / f"run{k:05d}_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        for f in self.files:
            shutil.copy(f, d / f.name)
        from .oxdna_io import write_conf
        (self.start_writer or (lambda s, p: write_conf(p, s.load())))(start, d / "start.conf")
        text = (self.template.replace("@SEED@", str(seed)).replace("@CONF@", "start.conf")
                .replace("@STEPS@", str(self.steps)))
        for key, val in self.extra.items():
            text = text.replace(f"@{key}@", str(val))
        (d / self.input_name).write_text(text)
        cwd = os.getcwd()
        t0 = time.time()
        try:
            os.chdir(d)
            with oxpy.Context(print_coda=False):
                inp = oxpy.InputFile()
                inp.init_from_filename(self.input_name)
                mgr = oxpy.OxpyManager(inp)
                mgr.run_complete()
        finally:
            os.chdir(cwd)
        res = self.feature_fn(d, start)
        feats, refs = (res.features, res.refs) if isinstance(res, RunResult) else res
        return RunResult(np.asarray(feats, float), list(refs), dict(seed=seed, steps=self.steps, wall=time.time() - t0, dir=str(d)))

    def run(self, starts, seeds, round_id=0):  # pragma: no cover
        return [self._one(k, s, int(sd), round_id) for k, (s, sd) in enumerate(zip(starts, seeds))]


# --------------------------------------------------------------------------- driver
class AdaptiveDriver:
    """Rounds of (select start states -> run short simulations -> update the data).

    Parameters
    ----------
    runner : object with ``run(starts, seeds, round_id)``
    n_clusters : number of k-means states
    lag : MSM lag in frames
    strategy : one of ``STRATEGIES``
    runs_per_round : number of simulations launched per round
    refit_every : refit the k-means on all frames every this many rounds (0 = never after the
        first fit; states then keep their meaning, which makes the history comparable)
    initial_refs : start references used by the strategy ``initial``
    callback : ``callback(driver, round_id)`` after every round (e.g. error against a known truth)
    """

    def __init__(self, runner, n_clusters: int, lag: int, strategy: str = "least_counts",
                 runs_per_round: int = 20, seed: int = 0, refit_every: int = 0, dt: float = 1.0,
                 initial_refs=None, callback=None, scale=None):
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        self.runner = runner
        self.n_clusters = n_clusters
        self.lag = lag
        self.strategy = strategy
        self.runs_per_round = runs_per_round
        self.refit_every = refit_every
        self.dt = dt
        self.callback = callback
        self.scale = scale
        self.rng = np.random.default_rng(seed)
        self._seed_counter = int(self.rng.integers(1, 2 ** 31 - 1))
        self.initial_refs = list(initial_refs) if initial_refs is not None else None
        self.results: list[RunResult] = []
        self.disc: KMeansDiscretizer | None = None
        self.history: list[dict] = []
        self.round_id = 0
        self.frames_total = 0
        self.steps_total = 0
        self.wall_total = 0.0

    # ---- data
    def add(self, results):
        for r in results:
            if len(r.refs) != len(r.features):
                raise ValueError("RunResult.refs must have one entry per frame")
            self.results.append(r)
            self.frames_total += len(r.features)
            self.steps_total += int(r.meta.get("steps", 0))
            self.wall_total += float(r.meta.get("wall", 0.0))
        if self.initial_refs is None and not self.history and results:
            self.initial_refs = [r.refs[0] for r in results]

    @property
    def features(self):
        return [r.features for r in self.results]

    def fit(self):
        self.disc = KMeansDiscretizer(self.n_clusters, scale=self.scale, seed=int(self.rng.integers(2 ** 31))).fit(self.features)
        return self.disc

    @property
    def dtrajs(self):
        return self.disc.assign(self.features)

    def counts(self):
        return state_counts(self.dtrajs, self.disc.n_states)

    def msm(self, lag: int | None = None):
        return MSM.estimate(self.dtrajs, self.lag if lag is None else lag, self.dt, True, True, self.disc.n_states)

    # ---- one round
    def _pick(self):
        n = self.runs_per_round
        if self.strategy == "initial":
            ref = self.initial_refs
            return [ref[(self.round_id * n + i) % len(ref)] for i in range(n)], [-1] * n
        dtr = self.dtrajs
        cnt = state_counts(dtr, self.disc.n_states)
        states = select_starts(self.strategy, cnt, n, self.rng)
        pool = {}
        for ti, (d, r) in enumerate(zip(dtr, self.results)):
            for fi in np.where(np.isin(d, np.unique(states)))[0]:
                pool.setdefault(int(d[fi]), []).append((ti, int(fi)))
        starts = []
        for s in states:
            ti, fi = pool[int(s)][int(self.rng.integers(len(pool[int(s)])))]
            starts.append(self.results[ti].refs[fi])
        return starts, [int(s) for s in states]

    def step(self):
        if self.disc is None:
            self.fit()
        elif self.refit_every and self.round_id and self.round_id % self.refit_every == 0:
            self.fit()
        starts, states = self._pick()
        seeds = [self._seed_counter + i for i in range(len(starts))]
        self._seed_counter += len(starts)
        t0 = time.time()
        res = self.runner.run(starts, seeds, self.round_id)
        for r, s in zip(res, states):
            r.meta["start_state"] = s
            r.meta["round"] = self.round_id
        self.add(res)
        rec = dict(round=self.round_id, n_runs=len(self.results), frames=self.frames_total,
                   steps=self.steps_total, wall=self.wall_total, step_wall=time.time() - t0)
        self.history.append(rec)
        if self.callback is not None:
            self.callback(self, self.round_id)
        self.round_id += 1
        return rec

    def run(self, n_rounds: int, budget_frames: int | None = None):
        for _ in range(n_rounds):
            if budget_frames is not None and self.frames_total >= budget_frames:
                break
            self.step()
        return self.history
