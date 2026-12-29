# oxDNA-ENH lane ENV: builds of oxDNA master on ASU phx

Recipe for the builds used by the oxDNA-ENH programme (oxDNA master `f36f1f3a`, oxpy 3.7). Everything is built and tested on
phx **compute nodes** through Slurm (`-A YOUR_ACCOUNT -p general -q private`); never on the login nodes. Work area on phx:
`/scratch/$USER/oxdna_enh/` (`src/`, `build/<variant>/`, `install/<variant>/`, `pyenv/`, `smoke/`, `logs/`, `tools/`).

## Quick use

```bash
# inside an sbatch/srun job on a compute node
source /scratch/$USER/oxdna_enh/tools/env.sh cpu     # or cuda | mpi
python -c "import oxpy; print(oxpy.__file__)"
$OXDNA_BIN input_file                                 # oxDNA (cpu, cuda) or oxDNA_mpi (mpi)
```

`env.sh` loads the modules, puts the private Python 3.12 environment (numpy, scipy, matplotlib, scikit-learn, pytest, oat, mpi4py)
first on `PATH`, sets `PYTHONPATH` to the oxpy of the chosen variant, exports `OXDNA_PREFIX` and `OXDNA_BIN`, and adds
`$OXDNA_PREFIX/lib` to `LD_LIBRARY_PATH`. **Use one variant per process**: every variant has its own `oxpy/core.so`.

| variant | what | install prefix | toolchain |
|---|---|---|---|
| `cpu`  | CPU (double), oxpy | `install/cpu`  | gcc 12.3.0, cmake 3.30.0, python 3.12 |
| `cuda` | CUDA (mixed precision), oxpy | `install/cuda` (+ `lib/liboxdna_common.so`) | + cuda 12.6.1, archs 61 70 75 80 86 89 (SASS), 90 (SASS+PTX) |
| `mpi`  | CPU + MPI (`oxDNA_mpi`, PT_VMMC), oxpy, mpi4py | `install/mpi` | openmpi 4.1.7 (HPC-X) + gcc 12.3.0 |

## Files (this directory)

| file | use |
|---|---|
| `env.sh` | source on a compute node: `source env.sh cpu\|cuda\|mpi` |
| `sync_src_to_phx.sh` | local: `git archive` of a commit (default `f36f1f3a`) of `<OXDNA_CLONE>` to `phx:/scratch/$USER/oxdna_enh/src/oxDNA` |
| `deploy_tools_to_phx.sh` | local: copy this directory to `phx:/scratch/$USER/oxdna_enh/tools` (the sbatch scripts read `env.sh` and `patches/` from there) |
| `setup_phx_pyenv.sh` | sbatch (8 cores, ~2 min): conda-forge python 3.12 env in `pyenv/` (+ mpi4py built against openmpi 4.1.7, + oat from the source tree) |
| `build_phx_cpu.sh` | sbatch (16 cores, ~1 min): CPU + oxpy |
| `build_phx_cuda.sh` | sbatch (16 cores, ~2.5 min, no GPU needed): CUDA + oxpy. `ARCHS="70-real;80-real" sbatch ...` for a smaller build |
| `build_phx_mpi.sh` | sbatch (16 cores, ~1 min): MPI + oxpy; builds from a copy of the source with `patches/0001` applied |
| `lane_build_test.sh` | **local, one call per lane**: copies a lane worktree to phx, builds cpu/cuda/mpi (all executables of `build/bin`, new CMake targets included) and runs the tests, see "Lane branches" |
| `bench_mps_phx.sh` | sbatch (GPU): steps/s with 1/2/4/8 processes per GPU, without and with MPS, plus one-core CPU baseline (see "GPU throughput and MPS") |
| `bench_sensitivity_phx.sh` | sbatch (GPU): which input settings change the GPU speed of a small run (answer: none of those tried) |
| `smoke_phx.sh` | sbatch: verification of one variant (`--export=ALL,VARIANT=cpu\|cuda\|mpi`, distinct `-J` name per run, `--gres=gpu:v100:1` for cuda) |
| `patches/0001-*.patch` | master does not compile with `-DMPI=ON` (see below) |
| `patches/0002-*.patch` | master's `examples/OXPY_FFS` scripts fail (see below); apply to a copy of the example |

## From scratch

```bash
tools/enh_env/sync_src_to_phx.sh f36f1f3a && tools/enh_env/deploy_tools_to_phx.sh        # local
ssh phx   # (bash -l) then on the login node only SUBMIT:
cd /scratch/$USER/oxdna_enh/tools
sbatch setup_phx_pyenv.sh                       # once; wait for PYENV_OK in logs/pyenv_<id>.out
sbatch build_phx_cpu.sh; sbatch build_phx_cuda.sh; sbatch build_phx_mpi.sh
sbatch --export=ALL,VARIANT=cpu  -J enh_smoke_cpu  -c 8 smoke_phx.sh
sbatch --export=ALL,VARIANT=mpi  -J enh_smoke_mpi  -c 8 smoke_phx.sh
sbatch --export=ALL,VARIANT=cuda -J enh_smoke_cuda_v100 -c 8 --gres=gpu:v100:1 smoke_phx.sh
```

## Lane branches (C++ ports, new executables): one call to build and test

```bash
tools/enh_env/lane_build_test.sh <lane> <WORKTREES>/<lane> [cpu] [cuda] [mpi]     # default: all three
```

* Copies the worktree (tracked + untracked, not ignored files) to `phx:/scratch/$USER/oxdna_enh/src_lanes/<lane>` (`COMMIT` = HEAD, `-dirty` if uncommitted).
* Submits per variant one build job (`build_phx_<variant>.sh`, `ENH_LANE=<lane>`: it installs **every executable** that CMake puts in
  `build/bin`, e.g. `oxDNA_umbrex`, `oxDNA_diag`, `oxDNA_msm`, plus the oxpy of the branch) and one test job that starts when the build succeeded
  (`smoke_phx.sh`): engine smoke, the repository suite at `quick` level for **every folder in `test/test_folder_list.txt`** of the branch
  (cpu variant: add your new test folders there), the oxpy test, the OXPY_FFS and REMD/PT_VMMC smoke runs, and finally your own hook
  `test/lane_tests.sh` if the branch has one (it runs with `OXDNA_BIN`, `OXDNA_PREFIX`, `ENH_VARIANT`, `W` set; exit 0 = pass; GPU parts only when `ENH_VARIANT=cuda`).
  Add `RUN_OAT=1` to the environment of the call to include the 18-minute oat test suite.
* Installs to `install/lanes/<lane>/<variant>/{bin,lib,python}`. In your own jobs: `export ENH_LANE=<lane>; source /scratch/$USER/oxdna_enh/tools/env.sh cuda`.
* Logs: `/scratch/$USER/oxdna_enh/logs/{build_<variant>_<id>.out,smoke_enh_<lane>_<variant>_<id>.out}`; pass = `SMOKE_<variant>_ALL_PASS`.
* Needs no change of the CMake files for a new executable that is added with `ADD_EXECUTABLE` in `src/CMakeLists.txt` (output dir `build/bin`).
  New CUDA code must compile with CUDA 12.6.1 and gcc 12.3 (C++14), as the AGENTS.md already demands.
* Verified end to end on this branch itself (lane name `envtest`, cpu + mpi): both builds and both test jobs passed.

## GPU throughput and NVIDIA MPS on phx (measured 2026-12-28, `bench_mps_phx.sh`, CSVs in `<WORK>/env/bench/`)

Setup: CUDA build (mixed precision), MD with the `john` thermostat, 20000 steps per process (one-core CPU baseline: 200000 steps), DSDNA8 = 16-nt
DNA2 duplex, 1KIS = 32-nt RNA2 kissing complex (the stock oxRNA2 development structure `1KIS_stock_n00` of the oxrna_ff programme, conf from its MC2 run;
box 80, `verlet_skin` 0.5, T 310.15 K, 0.125 M). Rate = steps / `Total Running Time` of each process (start-up excluded), processes started together on **one** GPU.
**These are tiny systems: a single process is launch-bound, not compute-bound.**

Aggregate steps/s per GPU (all processes together); in brackets the same expressed in cores of that node's CPU (one-core run of the same MD input):

| GPU (cc, node) | system | 1 proc | 2 procs | 4 procs | 8 procs | 1 CPU core |
|---|---|---|---|---|---|---|
| **no MPS** | | | | | | |
| V100-SXM2-16GB (7.0, pcg001) | DSDNA8 | 8823 | 4003 | 3689 | 3780 | 16964 |
| | 1KIS | 4667 | 2856 | 2837 | 2909 | 8650 |
| A100-PCIE-40GB (8.0, pcg053) | DSDNA8 | 9907 | 2673 | 2650 | 2658 | 23537 |
| | 1KIS | 5659 | 2235 | 2246 | 2238 | 11814 |
| RTX A6000 (8.6, pcg018) | DSDNA8 | 12865 | 4863 | 4754 | 17168 (one process ran alone for part of the time, min 669, max 12479) | 27117 |
| | 1KIS | 7568 | 3837 | 3825 | 3767 | 14701 |
| **with MPS** | | | | | | |
| V100 | DSDNA8 | 8104 | 16402 | 30524 | 56474 (3.3 cores) | |
| | 1KIS | 4635 | 9469 | 18662 | 35551 (4.1 cores) | |
| A100 | DSDNA8 | 9665 | 19847 | 36578 | 67783 (2.9 cores) | |
| | 1KIS | 5631 | 11392 | 22159 | 41532 (3.5 cores) | |
| A6000 | DSDNA8 | 12645 | 25319 | 47943 | 91394 (3.4 cores) | |
| | 1KIS | 7515 | 15169 | 30150 | 58839 (4.0 cores) | |

16 processes on one A6000 (16 cores, `NPROCS=16`): without MPS 5223 (DSDNA8) / 4209 (1KIS) aggregate; **with MPS 159745 (DSDNA8, per process 9984) / 115206 (1KIS, per process 7200)** = 5.9 / 7.8 cores' worth of that node's CPU.
Not measured: 16 processes on V100/A100 (job cancelled in the queue), 32 processes, systems above 32 nt.

Readings (MEASURED, 1 run per cell, no repeats; per-process scatter between the processes of one cell is 2-6 % with MPS):
1. **Never run several oxDNA CUDA processes on one GPU without MPS**: the GPU is time-sliced and the aggregate rate falls to 0.2-0.5 of ONE process.
2. **With MPS the scaling to 8 processes per GPU is almost linear** (per-process rate drops 4-13 % at 8 processes). Use MPS and 4-8 windows/replicas per GPU for systems of this size (16-32 nt); more may still pay (the A6000 still scales at 16 processes, see below).
3. For these tiny systems **one GPU process is only 0.4-0.55 of one CPU core**, and a whole GPU at 8 MPS processes is worth only 3-4 cores of the node. A node's CPU cores (8 independent CPU MD or VMMC runs) give more total throughput than one GPU for 16-32 nt systems; GPUs pay for systems of a few hundred nucleotides and up (not measured here).
4. No input setting tried changed the single-process speed (`bench_sensitivity_phx.sh`, A6000: `verlet_skin` 0.05/0.2/0.5, DNA vs DNA2, energy/trajectory every 500 steps, `CUDA_sort_every` 500: 12.0-14.0k steps/s).
5. A GPU job that spawns helper processes (the OXPY_FFS FLUX stage: eight python workers with `manager.run(1)`) is the worst case: it is time-sliced and ~10x slower per step than one CPU core.

MPS recipe (what `bench_mps_phx.sh` does; works for an unprivileged user inside a Slurm job, `nvidia-cuda-mps-control` is in the default PATH of the GPU nodes):
```bash
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps/pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps/log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d                      # only if pgrep -u $USER -f "nvidia-cuda-mps-control -d" finds none of ours
# ... start the processes IN THIS ENVIRONMENT (the variables must be set when each process starts) ...
tail $CUDA_MPS_LOG_DIRECTORY/control.log        # NEW CLIENT lines;  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv  lists nvidia-cuda-mps-server + the oxDNA processes
echo quit | nvidia-cuda-mps-control             # at the end, when no client is left
```
Verified on V100, A100 and A6000 nodes (60 `NEW CLIENT` lines in `control.log` per job, `nvidia-cuda-mps-server` in the compute-apps list - together with the 4 oxDNA processes on the V100 node -, daemon shut down cleanly).
Give each job as many CPU cores as GPU processes (every process spins one core). One GPU per job (`--gres=gpu:<type>:1`): MPS then serves the GPU(s) that Slurm exposes in `CUDA_VISIBLE_DEVICES`.
CUDA architecture flags: V100 = 7.0, A100 = 8.0, A6000 = 8.6 (also on phx: GTX1080 6.1, RTX2080/RTX6000 7.5, A30 8.0, A40 8.6, RTX4500 8.9); the build has SASS for all of them (`cuobjdump` in the smoke log) plus PTX for 9.0.

### Restraint forces and observables on CUDA (master `f36f1f3a`; READ from `src/CUDA/Backends/MD_CUDABackend.cu:135-220` and `src/Forces/ForceFactory.cpp`)

| input type (`type =`) | class | CUDA |
|---|---|---|
| `mutual_trap` | MutualTrap | **yes** (needs the symmetric two-entry form, as on the CPU; one-sided is non-conservative, RECON S1) |
| `lowdim_trap` | LowdimMovingTrap | yes |
| `trap`, `skew_trap`, `string` (ConstantRateForce), `twist`, `generic_central_force`, `com` (COMForce) | | yes |
| `repulsion_plane`, `attraction_plane`, `repulsion_plane_moving`, `sphere`, `sphere_smooth`, `repulsive_sphere_moving`, `repulsive_kepler_poinsot`, `ellipsoid`, `LJ_wall`, `LJ_cone`, `yukawa_sphere` | | yes |
| `meta_com_trap` (LTCOMTrap), `meta_coordination` (LTCoordination) | metadynamics grid-bias forces | yes (`CUDA_sort_every` must be 0; `meta_coordination` with `hb_cutoff` uses the oxDNA2 H-bond function, so `switching_function` for RNA) |
| `meta_2D_com_trap`, `meta_atan_com_trap`, `meta_com_angle_trap` | LT2DCOMTrap, LTAtanCOMTrap, LTCOMAngleTrap | **no** (exception at start-up) |
| `constant_trap`, `hard_wall`, `sawtooth`, `alignment_field` | | **no** (exception at start-up) |

Limits: at most `MAX_EXT_FORCES` = 15 forces per particle; external forces need `CUDA_sort_every = 0`; `use_edge` only in mixed/float precision.
**Observables have no CUDA implementation** (only `ParticleStress` mentions CUDA): every observable and order parameter (`distance`, `hb_list`, `bond` / `OrderParameters`, ...) is evaluated on the CPU
with the configuration copied from the GPU (`MD_CUDABackend::_gpu_to_host`) at the step where an output is due; so on CUDA keep `print_*_every` large (hundreds of steps) when an observable is expensive.
VMMC, MC, MC2 and PT_VMMC have no CUDA backend.

## Design decisions

* **`NATIVE_COMPILATION=OFF`** (no `-march=native`): the build node and the run node differ (CPU nodes of several generations).
  Binaries run on every phx node. Performance cost not measured.
* **CUDA 12.6.1, not 13.x**: CUDA >= 13 dropped sm_61 and sm_70 (GTX 1080, V100 = most phx GPUs). Architectures are given
  explicitly through `CMAKE_CUDA_ARCHITECTURES` (the default `CUDA_COMMON_ARCH=ON` would compile every arch nvcc lists).
  Precision: `-DCUDA_DOUBLE=OFF` (mixed), the usual production setting; `use_edge` needs it.
* No `make install`: that would `pip install` oxpy (and oat) into the environment. The staged package `build/python/oxpy` is copied
  to `install/<variant>/python/oxpy`, so the three variants coexist. oat is installed once in `pyenv/`.
* No zstd (`ZSTD_ENABLED=OFF`): it would be fetched from GitHub at configure time; enable it only if compressed trajectories are needed.
* The source tree on phx is a `git archive` (no `.git`): the binaries report `GIT_COMMIT=none`; the commit is in `install/<variant>/COMMIT`.
* Slurm: `mpirun` inside a single-task allocation sees one slot; the smoke test sets `OMPI_MCA_rmaps_base_oversubscribe=1`. For real
  MPI runs request `--ntasks=N` instead.

## Problems of master `f36f1f3a` found while building (not fixed on master; do not push to master)

1. **`-DMPI=ON` does not compile.** `src/Backends/PT_VMMC_CPUBackend.cpp:153-159` calls `strcat()` on `_init_hist_file`, `_last_hist_file`,
   `_traj_hist_file`, which are `std::string` members of `VMMC_CPUBackend` since the `print_traj_hist_file` change (#197).
   Fix = `+= extra` (patch `0001`, 3 lines). The `_have_us` (umbrella) path of PT_VMMC was never exercised before; it is now compiled
   but **not run** by the smoke test (the example has no umbrella weights).
2. **`examples/OXPY_FFS` is broken**: the scripts set `print_conf_interval`/`print_energy_every` = `"1e20"` and `ffs_utils.py` has
   `print_every = 1e20`; the stricter integer parsing of #260 rejects it (`The value '1e20' ... is out of range`), so every worker dies
   at start-up. Patch `0002` uses `1e18`. The FFS lane must apply it (or equivalent) in its branch.
3. `test/TestSuite.py --threads N` fails (`range(str)`): the value is not converted to int. Use one process per folder list (as `smoke_phx.sh`).
4. `test/OXPY` compares text files exactly: on this build `last_nucleotide.dat` differs from the reference in the last printed digit
   (max abs diff 3.6e-5 after 1000 MD steps; round-off amplified, other compiler/CPU than the reference). The smoke test compares numerically (tol 1e-3).
