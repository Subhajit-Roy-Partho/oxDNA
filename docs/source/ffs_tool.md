# oxDNA_ffs: forward flux sampling in C++

`oxDNA_ffs` is a stand-alone program that runs direct forward flux sampling (FFS, Allen, Frenkel and ten Wolde, *J. Chem. Phys.* **124**, 194111 (2006)) with the oxDNA `FFS_MD` CPU backend. It is built together with oxDNA, reads an ordinary oxDNA input file and needs neither Python nor `oxpy` at run time. It replaces the Python scripts of `examples/FFS_example` and `examples/OXPY_FFS` for jobs that need many trials: the system is loaded once and every trial restarts the integrator in place, so there is no process start-up, topology parsing or configuration parsing per trial. The method itself is described in [the FFS section](ffs.md); this page documents the tool.

The program is a port of the Python reference driver `utils/ffs` (`ffs_core.py`, `run_ffs.py`), which remains in the repository as the reference oracle for the tests. The two drivers write the same files (see [Output files](#output-files)) and can read each other's work directories.

## What it computes

* **flux** $\Phi_{A,0}$: number of first forward crossings of interface $\lambda_0$ after the last visit to A, divided by the simulated time of the A-labelled trajectory. In the default *continuing* mode every walker is one trajectory made of cycles: a forward leg from A to $\lambda_0$ (the crossing configuration is stored) followed by a back leg that ends in A. If the back leg reaches B first, the trajectory is rewound to the A configuration that started the cycle (the time up to the B hit counts, nothing after it). In *restart* mode (the scheme of `examples/OXPY_FFS`) every crossing is the first arrival at $\lambda_0$ of a fresh run from one configuration in A and the flux is the inverse of the mean first-arrival time. A restart flux is **not** the FFS flux (it misses the re-entries after a failed attempt); with A next to $\lambda_0$ it gave a rate far below unbiased MD (`utils/ffs/PROTOCOL_ffs_addendum_rate.md`). Keep it only to reproduce that example.
* **stage probabilities** $P(\lambda_{i+1}|\lambda_i)$: trials start from a uniformly chosen stored crossing configuration of interface $i$ with new random numbers and new momenta, and succeed when interface $i+1$ is reached before A. The successes are stored and form the pool of the next stage.
* **rate** $k_{AB} = \Phi_{A,0}\prod_i P(\lambda_{i+1}|\lambda_i)$, with the errors described below.
* **committor test** (optional): shots from configurations of one interface until B or A, and a homogeneity test of the committor (is the order parameter a good reaction coordinate at that interface?).

Error estimates (all in `report.json`/`report.txt`):

* flux: jackknife over walkers (`se_walkers`, needs at least 3 walkers) and a renewal estimate from batch means of 10 cycles (`se_renewal`); `flux_upper95 = 3/T` if no crossing was seen;
* stage probability: binomial error `se_binom` and a bootstrap over the *starting configurations* `se_boot` (trials started from the same configuration are correlated, the binomial error alone is too small when the success probability depends on the configuration). Use `se_boot`;
* rate: first-order propagation of the flux (renewal) error and the bootstrap errors, per replica and pooled; independent *replicas* (own walkers, own pools) give the error of the final rate that does not rely on these assumptions (`combined_replicas`: mean, standard error, geometric mean, relative spread);
* committor: Pearson chi-square of the per-configuration B fractions around the pooled fraction with a Monte-Carlo p-value; `coordinate_sufficient` is false when p < 0.01.

## Building

The tool is an ordinary CMake target and is built by `make` together with oxDNA (CPU only; the executable does not need a CUDA build):

```bash
mkdir -p build && cd build
cmake ..
make -j4 oxDNA_ffs      # or just `make`
```

`build/bin/oxDNA_ffs` is created. The library is compiled with `-ffast-math`; the sources of the tool are compiled with `-fno-fast-math` because the estimators and the report writer rely on `NaN` and infinity. `make test_ffs` runs the tests (see [Validation](#validation)).

## Running

```bash
oxDNA_ffs input [phase ...] [key=value ...]
```

Phases: `flux`, `stages`, `committor`, `report` (default `flux,stages,report`, or the key `ffs_phases`), and the diagnostic phase `trial`. Words on the command line replace `ffs_phases`; `key=value` words override keys of the file. Relative paths in the input file are relative to the directory of the input file. Every phase is restartable: run the same command again after a crash, a time limit or a kill, and finished cycles and trials are not repeated.

### The input file

The file is an oxDNA input file. The model keys are those of an `FFS_MD` simulation: `interaction_type` (`DNA`, `DNA2`, `DNA3`, `RNA`, `RNA2`, and the `_nomesh` variants of the DNA ones; every other interaction is refused, because the force loop of the backend only contains their terms), `T`, `dt`, `thermostat` (a stochastic thermostat is required), `topology`, `conf_file` (the starting configuration, which must be in A), `order_parameters_file`, `salt_concentration`, ... Keys that would create output or restart machinery (`external_forces`, `log_file`, `data_output_*`, `checkpoint_*`, ...) are ignored. `sim_type`, `backend`, `steps`, `seed`, `refresh_vel` and the output files are set by the tool.

| key | meaning | default |
|---|---|---|
| `ffs_engine` | `oxdna` (the `FFS_MD` backend) or `toy` (lattice toy with an exact solution, used by the tests) | required |
| `ffs_engine_mode` | `inproc`: re-initialise the loaded system for every trial; `fork`: fork a child of the loaded process for every trial (reference for benchmarks and an independent check) | `inproc` |
| `ffs_workdir` | work directory (flux and stage files, `store/`, `ffs.log`, report) | required |
| `ffs_seed` | base seed; the seed of every cycle and trial is a deterministic function of it | required |
| `ffs_replicas`, `ffs_walkers` | independent replicas, flux walkers per replica | required, 4 |
| `ffs_replica_list` | comma-separated replicas this process works on (several processes or nodes can share one work directory) | all |
| `ffs_workers` | worker processes (the farm); 0 runs everything in the calling process | 1 |
| `ffs_max_wall_s` | no new cycle or trial starts after this wall time (the run can be continued) | none |
| `ffs_flux_mode` | `continuing` or `restart` | `continuing` |
| `ffs_flux_cycles` | cycles (crossings) per walker | required |
| `ffs_flux_warmup_steps` | steps before a walker's trajectory is brought to A | 0 |
| `ffs_flux_leg_steps` | maximum length of one leg | 1e9 |
| `ffs_flux_max_total_steps` | step budget of a walker; a walker that runs out of budget records its time as a `tail` | 1e12 |
| `ffs_back_target` | condition that ends the back leg; anything except `A` is the deliberately wrong rule of the negative control | `A` |
| `ffs_stage_trials` | comma-separated number of trials per stage (one number per stage, `n_interfaces - 1` numbers) | required |
| `ffs_stage_max_steps` | maximum length of a trial; longer trials are recorded as `timeout` and counted as failures (and as successes in `P_upper`) | 1e9 |
| `ffs_refresh_velocities` | draw new velocities at the start of every stage trial. Leave it `false`: with inertial Langevin dynamics, new velocities make about half of the trials turn straight back and the stage probabilities (and the rate) come out too low | `false` |
| `ffs_only_stage` | run only this stage (0-based) | all |
| `ffs_committor_interface`, `ffs_committor_confs`, `ffs_committor_shots`, `ffs_committor_max_steps` | committor test at interface `L<i>` with that many configurations and shots per configuration | off |
| `ffs_bootstrap`, `ffs_mc_samples` | bootstrap resamples (stage errors) and Monte-Carlo samples (committor p-value) | 2000, 20000 |
| `ffs_fast_step` | use the tool's copy of the `FFS_MD` step in which the energy-term lookups of the force loop are done once (bit-identical results, see [Performance](#performance)); `false` calls the backend's `sim_step()` | true |
| `ffs_cache_mb` | memory for parsed pool configurations in every worker | 512 |
| `ffs_fsync` | fsync the record files (at most once per second) | true |

Numbers of steps accept the usual notation (`2e5`).

### Stop conditions

The interfaces are named conditions on the order parameters of `order_parameters_file` (`bond` and `mindistance` parameters of `FFS_MD`): `ffs_cond_A` is the state A, `ffs_cond_L0`, `ffs_cond_L1`, ... are the interfaces in the order of the transition and the last one is the final state B. The expression syntax is that of the `ffs_file`: `<name> <op> <value>` with op one of `<  <=  >  >=  ==`; `&&` joins expressions (AND) and `||` joins alternatives (OR), `&&` binds stronger:

```
ffs_cond_A  = d1 > 8
ffs_cond_L0 = d1 <= 8
ffs_cond_L1 = d1 <= 5
ffs_cond_L2 = d1 <= 3
ffs_cond_L3 = d1 <= 2 || nb >= 1
ffs_cond_L4 = nb >= 1
```

Conditions are evaluated after every step, never before the first one; a run stops at the first listed condition that holds. Any other `ffs_cond_<name>` is available as a stop condition by name (for example for `ffs_back_target` or the `trial` phase). Interfaces that are crossed in the wrong order, or a state A that overlaps $\lambda_0$, are not detected; check them with the `trial` phase and the order-parameter output of a plain `FFS_MD` run.

The toy engine takes `toy_L`, `toy_barrier`, `toy_coupling`, `toy_p_y`, `toy_xA`, `toy_levels` (comma-separated, one entry per interface), `toy_width`, `toy_shift` and `ffs_toy_start` (`x,y`).

The input parser prints a harmless warning (`Multiple '=' symbols found in line 'ffs_cond_L0 = d1 <= 8'`) for conditions with `<=`, `>=` or `==`.

### Python driver (`utils/ffs/run_ffs.py`) to input keys

| TOML | input key |
|---|---|
| `seed`, `replicas`, `walkers`, `threads` | `ffs_seed`, `ffs_replicas`, `ffs_walkers`, `ffs_workers` (total workers, not per replica) |
| `[engine] input`, `start_conf`, `order_parameters_file` | the keys of the oxDNA input itself (`conf_file`, `order_parameters_file`, model keys) in the same file |
| `[engine.conditions] A = [["d1 > 8"]]` | `ffs_cond_A = d1 > 8`; `L3 = [["d1 <= 2"], ["nb >= 1"]]` becomes `ffs_cond_L3 = d1 <= 2 \|\| nb >= 1` (write a plain `||`) |
| `[flux] mode, cycles_per_walker, warmup_steps, leg_steps, max_total_steps` | `ffs_flux_mode, ffs_flux_cycles, ffs_flux_warmup_steps, ffs_flux_leg_steps, ffs_flux_max_total_steps` |
| `[stages] trials, max_steps, only_stage` | `ffs_stage_trials, ffs_stage_max_steps, ffs_only_stage` (`refresh_velocities`: `ffs_refresh_velocities`) |
| `[committor] interface, n_confs, n_shots, max_steps` | `ffs_committor_interface, ffs_committor_confs, ffs_committor_shots, ffs_committor_max_steps` |
| `run_ffs.py config.toml flux` | `oxDNA_ffs input flux` |

### Diagnostic phase `trial`

`oxDNA_ffs input trial ffs_trial_conf=conf.dat ffs_trial_seed=7 ffs_trial_steps=2000 ffs_trial_stops=L0,A ffs_trial_refresh=1 ffs_trial_repeat=1 ffs_trial_out=final.dat` runs the engine from a configuration and prints the event, the number of steps and timings; with `ffs_trial_repeat=n` it runs seeds `seed` ... `seed+n-1` and reports the throughput (used by the benchmarks). The final configuration is written in the oxDNA format. Its result equals that of the oxDNA binary with `sim_type = FFS_MD`, the same seed and the same condition (see [Validation](#validation)).

## Output files

All files are in `ffs_workdir`; one JSON object per line (jsonl), appended after every finished unit of work (records of a killed run are never torn: an incomplete last line is ignored and healed). The layout is that of the Python driver.

* `flux_r<rep>_w<walker>.jsonl`: `{"type":"start","cont":<handle>,...}`, one `{"type":"cycle","k":..,"t_f":..,"t_b":..,"cross":<handle>,"cont":<handle>,"b_hit":..,"cpu":..}` per finished cycle (`incomplete: true` if the budget ended inside the back leg), and `{"type":"tail",...}` for the time of an unfinished forward leg.
* `stage_r<rep>_s<stage>.jsonl`: `{"t":trial,"c":index of the starting configuration in the pool,"outcome":"success|fail|timeout","steps":..,"cpu":..,"handle":<handle or null>}`.
* `committor_L<i>.jsonl`: `{"c":..,"shot":..,"outcome":"A|B|timeout","steps":..,"cpu":..}`.
* `store/`: configurations that are referred to by handles (oxDNA text configurations with momenta, 17 significant digits). A handle is a path relative to `store/`.
* `report.json`, `report.txt`, `ffs.log`.

A pool is read back from these files, so it can be produced by one driver and used by the other. The configuration behind a handle is the *stored* one: after a configuration is written, the run continues from what the file parses to, so a resumed run and an uninterrupted one use identical states and give identical records (tested).

## Parallelism

The *farm* forks `ffs_workers` worker processes after the system has been loaded and the pools are known, so the workers share everything copy-on-write and need no start-up. The coordinator hands out tasks as workers become free (flux walkers, stage trials, committor shots) and is the only process that writes the record files. A worker that fails or dies stops the farm with an error message; the run is continued by starting the same command. One trial is a pure function of (starting state, seed): the seeds are `splitmix64` hashes of (`ffs_seed`, replica, stage or walker, trial or cycle, leg), so results do not depend on the number of workers or on the order of completion.

* *Several nodes*: replicas are independent. Start one `oxDNA_ffs` per node with a different `ffs_replica_list` and the same `ffs_workdir` on a shared file system, then run the `report` phase once. The stages of a replica run after its flux phase; the farm is organised per stage over the replicas of the list.
* *MPI*: not implemented (the replica-per-node scheme above covers the use case without a transport layer).
* *CUDA*: not implemented. The `FFS_MD` backend exists for CUDA (`FFS_MD_CUDAMixed`), but it was not tested here; see [Limitations](#limitations).

Random numbers: the tool uses its own generators (`std::mt19937_64`) for seeds, the choice of the starting configuration, the bootstrap and the committor test; trials are bit-identical to oxDNA's `drand48`-driven dynamics for the same seed. The Python driver uses numpy for the former, so the two drivers draw different trials for the same base seed: results agree statistically, not digit by digit.

## Validation

All commands below run from the repository root after `make oxDNA_ffs`; set `OXDNA_FFS_BIN` and `OXDNA_BIN` to the executables of the build (they default to `build/bin`).

```bash
python3 test/FFS/test_oxDNA_ffs.py          # toy tests, seconds
python3 test/FFS/test_oxDNA_ffs_engine.py   # oxDNA engine against the oxDNA binary (RNA2 8-bp duplex)
make test_ffs                                # both
```

The reference values of the toy are those of `utils/ffs/toy_chain.py` (`ToyChain(barrier=7, coupling=3, p_y=0.02).exact_ffs()`: flux 6.7583e-4 per step, P = 0.168726, 0.294272, 0.505854, 0.779542, rate 1.32323e-5). Results of the runs behind this page (ringtail, 2026-12-28/29, commit of this page):

**Toy, exact solution (`test_oxDNA_ffs.py`)**

* flux, every stage probability and the rate agree with the exact values within 4 standard errors (3 replicas, as in `utils/ffs/test_ffs.py`): flux 6.41e-4 +- 0.09e-4 (the replica standard error of 3 replicas is itself noisy: 3.8 se low for this fixed seed, inside the tolerance of the test), rate 1.276e-5 +- 0.040e-5.
* a larger run (40 replicas x 4 walkers x 150 cycles, 4 stages x 2500 trials, 14 s) and the same experiment with the Python driver (`utils/ffs`, `toy_py_vs_cpp.py`): flux 6.729e-4 +- 0.054e-4 (C++) / 6.766e-4 +- 0.048e-4 (Python) / 6.758e-4 (exact); P = 0.1687, 0.2939, 0.5027, 0.7790 (C++), 0.1682, 0.2948, 0.5067, 0.7798 (Python), 0.1687, 0.2943, 0.5059, 0.7795 (exact), each +- 0.0012 to 0.0018; rate 1.305e-5 +- 0.015e-5 (C++) / 1.326e-5 +- 0.017e-5 (Python) / 1.3232e-5 (exact). Largest deviations: C++ vs Python |z| = 1.6 (P2), C++ vs exact |z| = 1.8 (P2), Python vs exact 0.5. Two more C++ runs with other seeds: rate 1.345e-5 and 1.322e-5 (+- 0.017e-5).
* negative controls (all detected): the wrong back-leg rule (back leg ending below L0) inflates the flux to 1.09e-3 +- 0.08e-3 (exact 6.76e-4, +62 %, > 4 se); an unreachable interface gives 0 crossings and the bound `flux_upper95 = 3/T`; a start outside A is refused (`could not reach A after warm-up`, no flux file written); the committor test flags the toy with a slow hidden variable (p-value 5e-5) and accepts the fast one (p-value 0.43); restart flux equals the inverse mean first-passage time (mean first-passage time 1474.7 vs exact 1524.1 steps, relative standard error of the estimate 2.6 %).
* restart: flux cycles and stage-0 trials of a run that was stopped and continued are identical to those of an uninterrupted run (records compared, `cpu` excluded); a torn last line of a jsonl file is ignored and healed.

**oxDNA engine against the oxDNA binary (`test_oxDNA_ffs_engine.py`, RNA2 8-bp duplex, and the DNA2 system below)**

* the final configuration of a run (3000 steps from `init.dat`, refreshed momenta; and 3000 steps continuing from a configuration with momenta) equals that of `oxDNA` with `sim_type = FFS_MD`, the same seed and the same input to 5e-13 (positions modulo the box) and 4e-15 (orientations, momenta), for the in-process and the forked engine; on the DNA2 72-nt system the same holds for 2000 and 3000 steps and for runs that stop on a condition at step 24889 (`d1 > 3.5`) and 8450 (`nb < 1 && d1 > 2.5`): same step, same event, same configuration. The fast step (`ffs_fast_step`, default) and the backend's own `sim_step()` give bit-identical configurations (difference exactly 0).
* a trial is a function of (state, seed) only: seeds 11, 12, 13 in one process give for 13 what a fresh process gives.
* wrong condition names, an unknown stop condition, an unsupported interaction (`LJ`), an unreachable interface (0 crossings, bound `3/T`) and a start configuration outside A are refused or detected.

**DNA control (`examples/OXPY_FFS` system, DNA2, 72 nt, pair 20/71, `ffs_cond_*` of `config_pilot.toml`: A = `d1 > 8`, L0 = `d1 <= 8`, L1 = `d1 <= 5`, L2 = `d1 <= 3`, L3 = `d1 <= 2 || nb >= 1`, L4 = `nb >= 1`)**

C++ tool and Python driver on the same pools, 2000 trials each (`stage_estimate` of the Python oracle applied to both files; the errors are the bootstrap over starting configurations):

| stage | pool | C++ | Python | z (C++ - Python) |
|---|---|---|---|---|
| 0 (L0 -> L1) | 20 crossing configurations of the pilot flux run | 15/2000, P = 0.0075 +- 0.0030 | 13/2000, P = 0.0065 +- 0.0020 | +0.28 |
| 1 (L1 -> L2) | the 15 successes of the C++ stage-0 run | 306/2000, P = 0.1530 +- 0.0400 | 318/2000, P = 0.1590 +- 0.0364 | -0.11 |

The report phase of the C++ tool and the Python estimator give the same errors on the same file (bootstrap errors 0.00294 vs 0.00296 and 0.04001 vs 0.03997; the difference is bootstrap noise). (The pools are tiny (pilot flux), so the bootstrap errors are large; the binomial errors are 0.0019 and 0.0081. Stage 1 agrees with the reference value of `examples/OXPY_FFS`, 0.1687 +- 0.0026. Stage 0 is not comparable with its reference value 0.0194, which belongs to a different flux definition and pool.) The unreachable-interface control (L0 = `d1 < 0`, 2 walkers x 1.5e6 steps) gives 0 crossings and `flux_upper95 = 1.0e-6 = 3/T`; a flux walker started from the bound configuration is refused (`could not reach A after warm-up`).

## Performance

All numbers are CPU seconds (user + system, including child processes) of one core of ringtail (aarch64, shared, load 50-100 during the runs, `nice 19`), for identical workloads: N runs of S steps from one configuration, a new seed for every run, refreshed momenta, no stop condition. "Python" is the engine adapter of `utils/ffs/oxdna_engine.py` (one oxDNA process per run, text configurations in and out), "fork" is `ffs_engine_mode=fork` (child of the loaded process per trial), "in-process" is the default engine; "no fast step" is the in-process engine with `ffs_fast_step=false`.

| workload | Python | C++ fork | C++ in-process, no fast step | C++ in-process |
|---|---|---|---|---|
| DNA2 72 nt, 1000 steps (100 runs) | 249.8 ms | 191.8 ms | 219.5 ms | **180.3 ms** (1.39x) |
| DNA2 72 nt, 40000 steps (10 runs) | 8729 ms | 7056 ms | 8504 ms | **7035 ms** (1.24x) |
| RNA2 16 nt, 1000 steps (300 runs) | 68.6 ms | 35.3 ms | 48.4 ms | **27.3 ms** (2.51x) |

Where the time goes (`oxDNA_ffs input trial ffs_trial_profile=1`):

* a complete oxDNA run of one step costs 8.6-12 ms of CPU for the 72-nt DNA system and 7.0-7.8 ms for the 16-nt RNA system, of which 3-4 ms is process start and dynamic linking; the rest is parsing the input, the topology and the parameter files and the configuration, building the lists, the first forces and writing the output. The Python adapter adds about 13 ms (DNA) or 5 ms (RNA) per trial for its temporary directory, input and condition files and text configurations. The in-process engine replaces all of this by 0.23 ms per trial (restoring the particles, rebuilding the neighbour lists, drawing momenta, first forces; DNA 72 nt); a forked child costs about 2 ms.
* a run of the oxDNA binary is also slower per step than the in-process loop (228 vs 217 us for DNA, 58 vs 48 us for RNA2, original `sim_step()` in both cases): the difference, about 10 us per step, is the per-step observable bookkeeping of `SimManager` (the `FFS_MD` backend formats its order-parameter values every step, among other things), which the in-process loop omits.
* integration: the force loop takes 97.1 % of a step for DNA2 72 nt (212 us per step) and 95.6 % for RNA2 16 nt (44.7 us); positions and first half step 2-3 %, neighbour-list checks 0.2-1 %, thermostat and order parameters 0.1 %. In the `FFS_MD` force loop every pair looks up its five or six energy terms in a `std::map` and repeats three `dynamic_cast`s; `ffs_fast_step` (default) looks them up once. Energies, forces and order parameters are unchanged bit for bit; a step becomes 180 us (-15 %) for DNA2 72 nt and 27.7 us (-38 %) for RNA2 16 nt. The plain `MD` backend needs 174 us per step for DNA2 72 nt, so the remaining cost is the oxDNA interaction code itself, which is where further speed-up has to come from (CUDA, or a faster CPU force loop).
* the speed-up of the tool over the Python driver is therefore large only for small systems and short trials (2.5x for 16 nt and 1000 steps, 1.4x for 72 nt) and tends to 1.2x for long trials of a 72-nt system, where almost all time is the force loop; the saving per trial is a constant of 30-70 ms.
* **file-system latency of the Python driver**: the Python driver `fsync`s every record under a lock. On the home file system of ringtail one fsync takes about a second, which made the Python stage-0 run (2000 trials, 3 threads) take 2710 s of wall time for 423 s of CPU, while the C++ tool (fsync at most once per second) took 557 s for 408 s of CPU (4.9x), and a stage-1 run (2000 trials of about 1.6e4 steps) took 4555 s (C++) and 4876 s (Python) with 6592 s and 6932 s of CPU (engine speed 4730 vs 4530 steps per second of engine time in the two drivers). With `os.fsync` disabled the Python driver needed 16.7 s of wall time for 100 stage-0 trials (as against 69.6 s with it).
* trials are scheduled dynamically over `ffs_workers` processes (the 2000-trial runs above used 3 workers).

Fork and in-process engines produce identical records (same outcomes, step counts, handles) for the same seeds; this was checked for 100 stage-0 and 10 stage-3 trials.

## Limitations

* CPU only. The `FFS_MD` backend recomputes the non-bonded terms of the DNA/RNA family itself; only the interactions listed above are supported.
* One box size and one set of particles per run (all configurations of a run must have the box of `conf_file`).
* The method assumptions of FFS apply (a single barrier, stochastic dynamics, interfaces ordered along one coordinate, A and B defined on the same order parameters); the committor test is the check of the coordinate.
* Pools are held per worker in memory (`ffs_cache_mb`); for million-particle systems use few workers or a small cache.
