# Markov state models and adaptive sampling (`oxDNA_msm`)

`oxDNA_msm` builds a Markov state model (MSM) from many short oxDNA runs and drives the adaptive
sampling that produces them. It is a stand-alone C++ tool: no Python or oxpy is needed at run time, so
it runs on any node that has the oxDNA build. It is configured with an oxDNA-style input file:

```bash
oxDNA_msm input_file       # mode = analyse | adaptive | selftest
oxDNA_msm --selftest       # built-in known-answer tests with negative controls
```

The Python package `utils/enh_msm` (numpy and scipy only) implements the same algorithms and is the
reference against which the C++ code is tested (`utils/enh_msm/tests/test_cpp_crosscheck.py`).

## What it does

* **Features.** Columns of a `data_output` file (for example the number of stem hydrogen bonds from the
  `hb_list` observable and an end-to-end `distance`) and, optionally, the RMSD of every frame of
  `trajectory.dat` to a native configuration (Kabsch/Horn superposition). Trajectories are streamed, one
  frame in memory at a time.
* **Discretisation.** k-means (k-means++ seeding, features divided by their standard deviation, threaded).
* **Count matrix** at lag $\tau$ (sliding window, no transitions across trajectory boundaries) and the
  strongly connected set of the count graph.
* **Reversible maximum-likelihood transition matrix** (fixed-point iteration $x_{ij} \leftarrow (c_{ij} + c_{ji}) /
  (c_i / x_i + c_j / x_j)$), stationary distribution, eigen-decomposition of the symmetrised matrix with a
  built-in Jacobi solver (no external linear-algebra library).
* **Implied timescales** versus lag with a bootstrap over trajectories (multi-threaded; every replicate has its own
  random stream, so the result does not depend on the number of threads).
* **Chapman-Kolmogorov test**: the lag-$\tau$ model propagated $k$ times against the lag-$k\tau$ model for coarse sets,
  with a bootstrap of the difference. A set and $k$ pass if $|\mathrm{pred}-\mathrm{est}| \le z\,\mathrm{sd} + a_\mathrm{tol}$
  (defaults $z = 3$, $a_\mathrm{tol} = 0.01$).
* **Transition path theory** for two sets: committors, reactive flux, rate, mean first passage times.
* **Stuck-data report**: disconnected communicating classes, unvisited sets, too few transitions between the sets,
  frozen trajectories (errors); unresolved timescales, sparse states (warnings).
* **Adaptive driver**: rounds of (fit k-means, choose start states, write start configurations, launch short runs,
  read features). Strategies `least_counts`, `inverse_counts`, `uniform_states`, `population`, `initial`.

## Analysis mode

```text
mode = analyse
run_list = runs.txt            # one run directory per line (each with obs.dat and trajectory.dat)
obs_columns = 1,2              # 0-based columns of obs.dat used as features
obs_skip_rows = 1              # drop the step-0 row of data_output files
trajectory_file = trajectory.dat   # optional: adds the RMSD to rmsd_reference as the last feature
topology = initial.top
rmsd_reference = native.conf
n_clusters = 100
lags = 2,4,8,16,32
frame_dt = 2500                # time (steps) between frames
set_feature = 0                # sets A and B from the cluster centres: A: feature >= set_a_min, B: feature <= set_b_max
set_a_min = 4.5
set_b_max = 1.5
n_bootstrap = 100
output = result                # writes result.txt
n_threads = 8
```

Alternatively `dtraj_file = file` reads discrete trajectories (one per line) and `set_a_states = 0,1` /
`set_b_states = 2,3` give the sets. The analysis lag is `analysis_lag` if given, otherwise the smallest lag at which the
two slowest timescales are flat (within max(15 %, 2 bootstrap standard errors) of their median over the larger lags) and the
Chapman-Kolmogorov test passes. The output file has one `name value...` line per quantity (`lag.<L>.timescales`,
`lag.<L>.M2_meta`, `stationary_distribution`, `dG_AB`, `mfpt_AB`, `dG_AB_ci95`, `stuck_flag`, ...).

### Comparison with direct long runs

`direct_run_list = file` (lines `<run directory> <group> <run id>`; directories with the same run id, for example the
segments of one long run, are concatenated in file order; groups `folded` / `unfolded` give the two-sided check) projects every
frame of the direct runs on the clusters of the MSM data and reports the population ratio of the sets A and B with a block bootstrap
(`direct_block`, `direct_bootstrap`) in `direct.all.dG_AB`, `direct.folded_start.dG_AB`, ..., and the hysteresis first-passage times
between A (feature >= `direct_a_min`) and B (feature <= `direct_b_max`) at frame level (`direct_frame_dt` steps per frame).

## Adaptive mode

```text
mode = adaptive
oxdna_binary = /path/to/oxDNA            # CPU or CUDA build
template_input = template.in             # oxDNA input with @SEED@, @CONF@, @STEPS@ and optional @NAME@ placeholders
substitute_TEMP = 340K                   # replaces @TEMP@
topology = initial.top
extra_files = op_stem.txt                # copied to every run directory
workdir = campaign
seed_run_list = seed_runs.txt            # existing runs that start the data set (needed on the first call)
strategy = least_counts
rounds = 10
runs_per_round = 200
steps_per_run = 300000
obs_columns = 1,2
obs_skip_rows = 1
rmsd_reference = native.conf
n_clusters = 100
launcher = local                         # local | commands
n_workers = 12                           # concurrent runs (CPU)
gpus = 0,1,2,3                           # CUDA: runs_per_gpu runs share every GPU (use NVIDIA MPS)
runs_per_gpu = 4
```

All state is in `workdir/runs.list`; a killed campaign resumes from it. With `launcher = commands` the tool
writes `workdir/rNNNN/jobs.txt` (one shell command per run) and waits for the `done` markers, so that a Slurm job
array or an MPI process farm (for example `mpirun -n 64 xargs -P1 ...` over the lines) can run the batch. For GPU
runs start the NVIDIA MPS daemon first and export its pipe/log directories; the runs inherit the environment.

## Building and testing

`oxDNA_msm` is built with the other executables (`cmake .. && make -j8 oxDNA_msm`). It needs only the C++14 standard
library and `std::thread`. `oxDNA_msm --selftest` runs the known-answer tests (Jacobi and LU solvers, MLE on expected
counts, sampled chain with known $T$, flat implied timescales, Chapman-Kolmogorov pass for a Markov chain and fail
for a hidden-cycle non-Markovian chain, TPT, stuck data, k-means). The agreement with the Python reference is tested with

```bash
OXDNA_MSM=build/bin/oxDNA_msm python -m pytest utils/enh_msm/tests/test_cpp_crosscheck.py
```

## Limits

The estimator is the reversible MLE on the largest strongly connected set; a short-run MSM is only as good as the
Markovianity of the discretisation, which the implied-timescale and Chapman-Kolmogorov checks test but cannot prove.
Rare transitions much slower than the run length are inferred only through chains of observed local transitions.
