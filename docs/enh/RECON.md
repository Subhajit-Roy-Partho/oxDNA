# oxDNA-ENH lane RECON (2026-12-28)

Scope: read-only recon of `<WORK>/oxDNA` (master, f36f1f3a). No branch, no commit, no change in that clone.
Tags: **MEASURED** = run in this lane (smoke tests on ringtail) or read in code with the line given; **REPORTED** = taken from a README/doc, not re-run; **HYPOTHESIS** = proposal, untested.
Paths are relative to `<WORK>/oxDNA/` unless absolute. Scratch on ringtail: `~/oxdna_enh_recon/` (master copy `master_src/`, CPU build `build_cpu/bin/oxDNA`, smoke runs `smoke/`, trap test `traptest/`). Inputs and raw distance files of the trap test are saved in `<WORK>/recon/traptest/`.

## 0. Headline findings (read this first)

1. **Existing machinery**: VMMC with umbrella sampling on bond-count / min-distance order parameters (CPU only); PT_VMMC temperature exchange (MPI, CPU only, **MPI is not installed on ringtail or locally**, so untested here); FFS_MD (CPU and CUDA mixed); metadynamics = grid-bias forces (`meta_*` external forces, CPU and CUDA for 1-D COM distance and coordination only) with the history update done in Python (oxpy); oxpy REMD example (temperature only). **There is no Hamiltonian (umbrella-window) exchange anywhere** and no OPES.
2. **Silent failures that matter for our protocols** (details in section 2.3): (a) a *one-sided* `mutual_trap` is wrong in MC and VMMC (MEASURED: VMMC variance of the restrained distance 0.329 vs 0.0108 for the two-sided pair; free chain 1.53); (b) `COMForce` and all `meta_*` (LT) forces cannot be used in MC/VMMC (potential() is cached per step / is a per-particle share), READ; (c) `coordination_type = hb_cutoff` (default) hard-codes the oxDNA2 hydrogen-bond function, so it is wrong for RNA2/DNA3; use `switching_function` for RNA; (d) `extrapolate_hist` and the PT_VMMC exchange use oxDNA1 stacking constants for RNA/RNA2/DNA3 and the PT code never sets `_oxRNA_stacking` for `RNA`; (e) README key `pt_attempt_every` is not read, the code reads `pt_every`.
3. **oxRNA3 patched engine (ringtail `native_v11`) is MC2 only**: no MD, no CUDA, no VMMC, no forces for the v1 terms; v1.1 lock is non-pairwise so VMMC cannot sample it. Master features that still work with it: MC2 `translation`/`rotation`/`oxrna3_state` moves, external forces through the per-particle `ext_potential` (with the one-sided caveat), observables, `FIRE`/`min` NOT (refused). It is built from an October-2026 oxDNA snapshot, not from master (90 differing paths vs master).
4. **Builds**: master CPU build (no MPI, no Python) = 39 s wall on ringtail (`nice -n 19 make -j8`, load 10-40); binary `<RINGTAIL_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA` runs MD, MC, VMMC (DNA, DNA2), FFS_MD and VMMC umbrella (DNA, RNA, RNA2) smoke runs. **oxpy cannot be built on ringtail** (system Python 3.13 has no complete dev headers: `patchlevel.h` missing) and **no MPI compiler** exists there: oxpy-based drivers (metadynamics, OXPY_FFS, OXPY_REMD, exchange driver) and PT_VMMC need a build on sol/phx (module environment not verified in this lane) or a venv/conda with headers.
5. **Gaps** (section 5): window exchange, FFS for RNA (engine support exists, no RNA test/driver), OPES and coordination x distance 2-D CV, MSM tooling, equilibrium diagnostics. Smallest changes are Python drivers plus two small C++ items (oxpy binding of `MutualTrap`, model-agnostic HB term in `meta_utils.cpp`).

## 1. Machinery in master, with minimal inputs

### 1.1 Backend selection

`src/Backends/BackendFactory.cpp:49-162` (MEASURED): `sim_type` = `MD` (CPU, CUDA mixed/float; default if absent), `MC` (CPU), `MC2` (CPU, modular moves), `VMMC` (CPU), `PT_VMMC` (only if built with MPI, `:111-120`), `min`, `FIRE` (CPU), `FFS_MD` (CPU, and CUDA only with `backend_precision = mixed`, `:138-157`). VMMC and PT_VMMC refuse `backend = CUDA`. `MD_MPIBackend` (`src/Backends/MD_MPIBackend.*`) is not referenced by the factory or CMake: dead code (MEASURED by grep).

### 1.2 VMMC (`VMMC_CPUBackend`, 1854 lines)

* Interaction whitelist, only checked when `interaction_type` is given: `DNA, DNA_nomesh, DNA2, DNA2_nomesh, RNA, RNA2, DNA2ModInteraction, DNA2SD, DNA3, NA` (`src/Backends/VMMC_CPUBackend.cpp:220-246`). Default (no key) is `DNA`.
* Umbrella/histogram keys (`:265-327`, docs `docs/source/input.md:123-153`): `umbrella_sampling`, `op_file`, `weights_file`, `last_hist_file` (default `last_hist.dat`), `traj_hist_file` (default `traj_hist.dat`, truncated at start `:281-283`), `print_traj_hist_file`, `init_hist_file` (restart), `safe_weights`/`default_weight`, `skip_hist_zeros`, `extrapolate_hist` (temperature reweighting of the histogram), `equilibration_steps` (no histogram before this step, `:368`), `maxclust`, `small_system` (N^2 algorithm, memory O(N^2), use only for small N), `preserve_topology`.
* Order parameters (`src/Utilities/OrderParameters.cpp:345-470`): `order_parameter = bond` (list of nucleotide pairs `pairK = i, j`, or ranges `a-b, c-d`; counted as formed when pair HB energy < `HB_CUTOFF = -0.1`, `src/defs.h:62`; a non-complementary pair (btype sum != 3) only logs a warning, `:419-426`), `mindistance` (min base-base distance over pairs, discretised by `interfaces`) and `twist`. Weights file: one line per OP state, `state ... weight`; for several OPs one integer column per OP (`src/Utilities/Weights.cpp:35-80`).
* Output: `last_hist.dat` rows `state  count_state_total  <U>... ` (columns: occupancy, energy sums, stacking sums, external-force energy sums; written by `Histogram`); the histogram records the *weighted* occupancy so unbiasing = divide by weight (see the melting scripts).

Minimal working input (the shipped example, run here with `steps = 3000`, MEASURED exit 0, `last_hist.dat` written; same for `RNA_DUPLEX_MELT` with `interaction_type = RNA` and with `RNA2` + `salt_concentration = 0.5`; files `examples/VMMC_MELTING/`, `examples/RNA_DUPLEX_MELT/`):
```
backend = CPU
sim_type = VMMC
ensemble = NVT
T = 72C
delta_translation = 0.22
delta_rotation = 0.22
steps = 5e4
topology = prova.top
conf_file = init.dat
umbrella_sampling = 1
op_file = op.txt            # {order_parameter = bond ; name = all_native_bonds ; pair1 = 0, 15 ...}
weights_file = wfile.txt    # "n weight" per state
extrapolate_hist = 64C, 68C, 70C
small_system = 1
use_average_seq = 0 ; seq_dep_file = seq.txt     # sequence-dependent parameters
energy_file = energy.dat
print_energy_every = 1e3
```
RNA: `interaction_type = RNA2`, `use_average_seq = 0`, `seq_dep_file = rna_sequence_dependent_parameters.txt` (repo root), `salt_concentration = <M>` (RNA2 key, `src/Interactions/RNAInteraction2.cpp:36-37`, default 1.0 M); `dh_lambda` default 0.3667258.
`list_type = cells` is needed by the MC2 `VMMC` move only (`src/Backends/MCMoves/VMMC.cpp:41-43,78`), not by `sim_type = VMMC`.

### 1.3 MC2 (`MC_CPUBackend2`) and its VMMC move

`sim_type = MC2` with `move_K = { type = translation|rotation|volume|molecule_volume|VMMC|shape|pivot|rotate_site ; ... prob = ... }` (`src/Backends/MCMoves/MoveFactory.cpp:31-39`, `MC_CPUBackend2.cpp`). The MC2 VMMC move (`MCMoves/VMMC.cpp`) is interaction-agnostic (needs `list_type = cells`) but has no umbrella/order-parameter machinery. This is the engine class that the oxRNA3 patch extends (section 3).

### 1.4 PT_VMMC (parallel tempering, MPI)

* Temperature replica exchange only (Hamiltonian fixed). Keys: `pt_temp_list` (mandatory, e.g. `325K, 335K, 345K, 355K`; one MPI rank per entry, else exception `PT_VMMC_CPUBackend.cpp:63`), `pt_every` (`:184`, default 1000), `pt_common_weights`. Each rank reads `conf_file` + rank id (`formed.dat0`, `formed.dat1`... `:43-46`). Example: `examples/PARALLEL_TEMPERING/inputPT`.
* Acceptance: `fact = exp(b1U1 + b2U2 - b2U1 - b1U2)` with stacking energies rescaled to the other temperature (`:328-377`); umbrella weights included (`:362-372`); external-force energy `fact *= exp((b1-b2)(U_ext_1 - U_ext_2))` (`:377`) which is the **temperature-only** formula (identical external Hamiltonian on both replicas assumed).
* Needs `cmake -DMPI=ON` (`src/CMakeLists.txt:252-259`). MPI compiler not available on ringtail/local: **not built, not run in this lane** (NOT VERIFIED).
* Silent problems: stacking-temperature scaling uses oxDNA2 constants only when `interaction_type == "DNA2"` (`:252`); the RNA test is `"RNA2" == ... || "RNA2" == ...` (`:254`) so `RNA` never sets the RNA branch; DNA3, DNA2_nomesh, DNA2SD, NA fall to oxDNA1 constants. The README (`examples/PARALLEL_TEMPERING/README`) names the key `pt_attempt_every` which the code does not read.

### 1.5 FFS_MD (`FFS_MD_CPUBackend`, CPU; `FFS_MD_CUDAMixedBackend`, CUDA mixed)

* Keys: `sim_type = FFS_MD`, `order_parameters_file`, `ffs_file` (`FFS_MD_CPUBackend.cpp:203-206`; docs `docs/source/input.md:236-252`). `ffs_file` holds `condition1 = { name >= 4 \n other < 2 }` blocks (terms of one condition are AND-ed, conditions are OR-ed: the run stops at the first condition that holds, `check_stop_conditions`, and prints which one). `action = stop_or/stop_and` is parsed in the example but not read by the CPU code (only `conditionN` keys are read, `init_ffs_from_file`, `:332-352`).
* Order parameters: `bond` (HB pair count, optional `cutoff` per parameter, default -0.1; in FFS only pairs with HB energy <= 0 are even offered `MAX_BOND_CUTOFF`, `FFS_MD_CPUBackend.h:18`, `.cpp:222`) and `mindistance` (distance parameters evaluated each step).
* CPU force loop is re-implemented in the backend (`pair_interaction_nonbonded_DNA_with_op`, `:209-243`): it adds HB, excluded volume, cross stacking, coaxial stacking (DNA/RNA via `DNAInteraction::COAXIAL_STACKING`, DNA2 via `DNA2Interaction`), Debye-Hueckel for DNA2/DNA3 and RNA2. Enum values of RNAInteraction and DNAInteraction coincide (0-6, DH = 7), so RNA/RNA2 work by construction (READ; only DNA2 smoke-tested here); any other interaction type (e.g. NA/DRH, `LJ`) falls through silently with an incomplete energy.
* CUDA FFS: HB/near-HB/distance precalc kernels for DNA, DNA3 and RNA (`src/CUDA/Interactions/CUDARNAInteraction.cu:421-432`, `CUDADNAInteraction.cu:205`); supports "master conditions" and in-engine flux generation (`ffs_generate_flux`, docs `input.md:241-252`).
* Python drivers: (i) `examples/FFS_example/FFS/{FLUX,I0I1,I1IF,PRUNE}/ffs_*.py` (README states python 2.7; flux + shooting; association of an 8-mer at 40C; `FFS_CUDA` has `input_flux`, `input_shoot`); (ii) **modern oxpy-based** `examples/OXPY_FFS/` (`scripts/ffs_flux.py`, `ffs_shoot.py`, `ffs_utils.py`, `example/input` with `interaction_type = DNA2`, `MD`, `backend = CPU`): interfaces by pair-based hybrid OP (distance and bond), 1 FLUX + 4 SHOOT stages, REPORTED reference results `docs`: flux 1.478e-6 /step, P = 0.01942, 0.1687, 0.3074, 0.001535, final rate 2.285e-12 /step (`examples/OXPY_FFS/README.md`); (iii) outside master: `<GITHUB>/ffs` is a clone of `JeDeveloper/ipy_oxDNA` (head c59fd9c): `ipy_oxdna/ffs/{ffs_program,flux_generator,ffs_shoot,ffs_interface,ffs_seperation}.py` (networkx graph of interfaces, parallel shooters), `umbrella/` (independent windows + WHAM/pymbar), `vmmc_umbrella/` (VMMC weights, windowing, auto-reweight), `metadynamics/`, `replicas/` (independent replicas, **no exchange**: grep for exchange/swap finds nothing in those packages), `seqdesign/`. master `utils/` contains no FFS tools (only `convert.py`, zstd helpers, `generate-sa.py`).

### 1.6 Metadynamics (`src/Forces/Metadynamics/`, `examples/METADYNAMICS/`)

* What is in C++: **lookup-table bias forces**, not an adaptive-bias engine. Force types (`ForceFactory.cpp`): `meta_com_trap` (`LTCOMTrap`, 1-D distance between two COMs, CPU+CUDA), `meta_2D_com_trap` (two distances, CPU only), `meta_atan_com_trap` (atan of the ratio of two distances, CPU only), `meta_com_angle_trap` (angle of three COMs, CPU only), `meta_coordination` (`LTCoordination`, continuous coordination number of listed pairs, CPU+CUDA, `LTCoordination.cpp`). Each holds a `potential_grid` (`xmin`, `xmax`, `N_grid`, comma-separated values; 2-D as rows separated by `|`) interpolated linearly; the force is the finite difference of the interpolant. CUDA dispatch: `src/CUDA/Backends/MD_CUDABackend.cu:206-217` (only `LTCOMTrap`, `LTCoordination`; other `meta_*` types hit the `throw` at `:223`); structs in `src/CUDA/Forces/metad_forces.cuh`.
* Where the history lives: `examples/METADYNAMICS/metad_interface.py` (oxpy): runs `N_walkers` oxpy simulations in processes, every `tau` steps reads the CV from an observable, deposits Gaussians (well-tempered: height `A exp(-V/dT)`, `dT` = DeltaT/T, `sigma`, `dX`, grid) and pushes the new grid into every walker with `force.potential_grid = grid` (`:340-352`); the next `manager.run()` calls `apply_changes_to_simulation_data()` which re-copies external forces to the GPU (`SimBackend.cpp:711`, `MD_CUDABackend.cu:314,708`). Multi-walker supported. Restart with `--continue_run`; outputs `bias/last_bias.dat`, `last_beta_fe.dat`. So: bias constant within one `tau` chunk; not OPES; **MD only**. Examples with reference output: `DS6` (6-bp duplex, coordination CV, TOML), `SINGLE_HELIX_BENDING` (CPU and CUDA runs, reference `final_free_energy.dat`, REPORTED).
* CVs available: COM-COM distance (1-D, 2-D), atan ratio, angle, coordination (`hb_cutoff`, `switching_function`, `mixed`). Not available: coordination x distance (2-D), RMSD/contact-map CVs, path CVs, OPES, bias exchange.
* The CV observables used for deposition: `data_output` with `type = distance` (`particle_1`, `particle_2`, `PBC`), `order_parameters`, `hb_list`, `coordination` (`op_file`), `contacts`, `contact_map`.

### 1.7 External forces (`src/Forces/`, docs `docs/source/forces.md`)

Registered types (`ForceFactory.cpp:63-90`): `string`, `sawtooth`, `twist`, `trap` (MovingTrap), `repulsion_plane`, `attraction_plane`, `repulsion_plane_moving`, `mutual_trap`, `skew_trap`, `lowdim_trap`, `constant_trap`, `sphere`, `sphere_smooth`, `com`, `LJ_wall`, `hard_wall`, `alignment_field`, `generic_central_force`, `LJ_cone`, `ellipsoid`, `yukawa_sphere`, `meta_*`, `repulsive_sphere_moving`, `repulsive_kepler_poinsot`. Enable with `external_forces = 1`, `external_forces_file = f`.

| force | file | acts on | CUDA (`MD_CUDABackend.cu:138-220`) | MC/VMMC-safe? |
|---|---|---|---|---|
| `mutual_trap` (particle, ref_particle, stiff, r0, PBC, rate, stiff_rate) | `MutualTrap.cpp:56-64` | force on `particle` only | yes | only as a symmetric pair of two entries (MEASURED, 2.3-S1) |
| `trap` MovingTrap (particle, pos0, dir, rate, stiff) | `MovingTrap.cpp:50-70` | single particle, absolute position | yes | yes (one-body) |
| `lowdim_trap` | `LowdimMovingTrap.cpp:59-80` | single particle, masked axes | yes | yes |
| `constant_trap` | `ConstantTrap.cpp` | single particle | not in the dispatch list | one-body |
| `com` COMForce (com_list, ref_list, stiff, r0, rate) | `COMForce.cpp:48-77` | on `com_list` particles | yes | **no** (2.3-S2) |
| `meta_*` | `Metadynamics/` | share per particle | 1-D COM, coordination only | **no** (2.3-S3) |

Notes: `MutualTrap::force` applies the pull to `particle` only; to restrain a pair in a conservative way one needs two entries (docs example `forces.md:100-118`). With two entries the force on each particle derives from the single potential `0.5 k (d-r0)^2` (the sum of the two entries' `potential()` counts it twice, so the printed `force_energy` is double, as `AGENTS.md` says). `COMForce` and `skew_trap` exist in CPU and CUDA; `CUDA_sort_every > 0` is refused with external forces (`MD_CUDABackend.cu:110-112`), at most `MAX_EXT_FORCES` per particle. oxpy exposes only `BaseForce.stiff/rate/pos0`, `MovingTrap.dir`, `RepulsiveSphere`, LT forces' `potential_grid` (`src/oxpy/bindings_includes/Forces/`); **`MutualTrap.r0` and `ref_particle` are not bound**.

### 1.8 Do the MC backends include external-force energy? (MEASURED by reading, plus the toy test of 2.3-S1)

* `MC_CPUBackend::sim_step` (`MC_CPUBackend.cpp:297-342`): `delta_E_ext = -p->ext_potential` is taken **after** `p->set_ext_potential()` is recomputed for the moved particle, then `+p->ext_potential` after the move; acceptance uses `delta_E + delta_E_ext`. Same in the MC2 moves `MCTras.cpp:56-82`, `MCRot.cpp:56,93`, `Pivot`, `RotateSite`, `ShapeMove`, volume moves. Only the **moved particle's own** forces enter (`BaseParticle::set_ext_potential`, `BaseParticle.cpp:89-97`: sum of `ext_force->potential` of forces attached to that particle).
* VMMC (`VMMC_CPUBackend.cpp:1335-1342,1390-1400,1424`; MC2 move `MCMoves/VMMC.cpp:318-335`): after the cluster is built from the interaction energies, `delta_E_ext` is accumulated over the **cluster members only** and applied as an extra Metropolis factor `pprime *= exp(-delta_E_ext/T)`; this is valid for a sum of one-body potentials. `p->ext_potential` of non-members is not refreshed, and the "old" value used for members is the cached one (refreshed for all particles only at the start of each `sim_step`, `:1337-1342`). `_U_ext` enters the histogram (`:1484`).
* External-force energy therefore enters MC/VMMC acceptance, but only correctly for one-body forces and for symmetric two-entry pair traps. Multi-particle restraints (COMForce, meta_*, one-sided traps) are mis-weighted (2.3).

### 1.9 MD thermostats and integrators

`src/Backends/Thermostats/ThermostatFactory.cpp:20-35`: `no`, `john`/`brownian`, `refresh`, `langevin`, `bussi`/`Bussi`, `srd`/`SRD`, `DPD`. CUDA: `no`, `brownian`, `langevin`, `bussi`, `refresh`, `srd` (files in `src/CUDA/Thermostats/`; docs say `no, brownian, langevin, bussi` on CUDA). `newtonian_steps`, `diff_coeff` or `pt`, `gamma_trans` (`input.md:84-93`). Barostat `use_barostat` MC-like. `min`, `FIRE` backends on CPU for relaxation.

### 1.10 MPI MD / replica exchange

* No MPI MD in master (dead `MD_MPIBackend`). Replica exchange options: (1) `PT_VMMC` (MPI, MC, T only); (2) `examples/OXPY_REMD/remd.py` (mpi4py + oxpy, **MD CPU or CUDA**, temperature exchange; `pt_temp_list`, `pt_move_every`; acceptance `min(1, exp((1/T_i - 1/T_j)(E_i - E_j)))` with `manager.system_energy()` re-evaluated after `manager.update_temperature()`, `remd.py:~100-130`; exchanges temperatures not configurations; `reshuffle.py` rebuilds the continuous trajectories). The script does not rescale velocities and computes the swap statistics with a typo (`rates[j] = exchange[0] / ...`, `:~172`). `mpi4py` is not installed on ringtail.
* `OxpyManager.update_temperature` -> `ConfigInfo::update_temperature` -> notifies `T_updated` (`src/Utilities/ConfigInfo.cpp:28-31`); DNA2/DNA3 interactions listen to it (`_on_T_update`). RNA2 stacking T dependence: not checked.

### 1.11 CUDA summary

| feature | CPU | CUDA |
|---|---|---|
| MD, thermostats | yes | mixed/float (double only with `-DCUDA_DOUBLE=ON`), `no/brownian/langevin/bussi` |
| interactions | all | DNA, DNA2, DNA3, RNA, RNA2, LJ, patchy, TEP, ANM/DNANM/RNANM/NANM, NA (DRH) (`CUDAInteractionFactory.cu:37-49`); `DNA2SD`, `DNA_relax`, `RNA_relax` not |
| VMMC, MC, MC2, PT_VMMC | yes | no |
| FFS_MD | yes | mixed precision only; DNA/DNA3/RNA kernels |
| external forces | all | the list in 1.7; `CUDA_sort_every` must be 0; `use_edge` not with double |
| metadynamics | via oxpy | 1-D COM + coordination |
| oxpy | yes | yes (CUDA build with `-DPython=ON`) |
Existing CUDA builds are on ringtail (RTX 4080, one GPU; `nvcc` not on the default PATH there).

## 2. RNA models and silent-failure list

### 2.1 What works with RNA / RNA2

| feature | RNA/RNA2 status | evidence |
|---|---|---|
| MD CPU/CUDA, MC, MC2 | yes (`RNA`, `RNA2` in both factories) | `InteractionFactory.cpp:75-76`, `CUDAInteractionFactory.cu:38` |
| VMMC + umbrella (bond OP) | yes (whitelisted); example `RNA_DUPLEX_MELT` | MEASURED smoke (RNA and RNA2 with salt 0.5, 3000 steps, exit 0, hist written) |
| `rna_sequence_dependent_parameters.txt` + salt | RNA2 reads `salt_concentration`, `dh_lambda`; seq-dep via `use_average_seq = 0` and `seq_dep_file` | `RNAInteraction2.cpp:36-44`; seq-dep not run in the smoke test (average parameters used) |
| FFS_MD CPU/CUDA | by shared enum and CUDA RNA kernels (READ), no RNA test in `test/` | 1.5 |
| external forces: one-body, symmetric traps | yes | 1.7 |
| metadynamics `switching_function` coordination, COM CVs | geometric, model-agnostic | 2.3-S6 |
| PT_VMMC | partially (T-scaling of stacking only correct for `RNA2` via the branch at `:254`) | 1.4 |
| `extrapolate_hist` | **wrong constants** for RNA | 2.3-S5 |

### 2.2 Note on VMMC hard-coded FENE window

`VMMC_CPUBackend::_particle_particle_bonded_interaction_n3_VMMC` rejects a bonded pair outside `|r_back - r0| < delta` with `r0 = 0.7525` (oxDNA1) also for `RNA`/`RNA2` (`VMMC_CPUBackend.cpp:396-419`), whereas the RNA model uses `RNA_FENE_R0 = 0.761070781` (`rna_model.h:361`). The mismatch (0.0086) only matters at the edge of the window. READ; not tested.

### 2.3 Silent-failure risks (each: where, effect, status)

* **S1. One-sided `mutual_trap` in MC/VMMC (and MD).** Moves of the ref particle do not see the trap (only the moved particle's own forces enter). MEASURED here (ringtail, `traptest/`, ssDNA 15-mer from `test/DNA/SSDNA15`, particles 0 and 14, r0 = 5.0, T = 300K, variance of d after 20 % burn-in, 10 blocks, 1 seed each, k = stiffness per entry):

  | run | var(d) | mean(d) |
  |---|---|---|
  | MD two entries k=10 | 0.00961 +- 0.00026 | 5.0040 |
  | MC two entries k=10 | 0.01012 +- 0.00023 | 5.0041 |
  | VMMC two entries k=10 | 0.01075 +- 0.00019 | 4.9996 |
  | MD two entries k=5 | 0.02043 +- 0.00035 | 5.0110 |
  | MC two entries k=5 | 0.01948 +- 0.00035 | 4.9990 |
  | VMMC two entries k=5 | 0.02058 +- 0.00046 | 5.0105 |
  | MC one entry k=10 | 0.01819 +- 0.00104 | 4.9995 |
  | VMMC one entry k=10 | **0.32948 +- 0.01797** | 4.9325 |
  | MD one entry k=10 | crashed after ~150k steps (bonded-distance error; non-conservative force, first attempt of one) | |
  | MC free | 1.36 +- 0.20 | 4.92 |
  | VMMC free | 1.53 +- 0.03 | 4.61 |

  Expected `var ~ kT/k` with `kT = 0.1`: 0.010 (k=10) and 0.020 (k=5). Two-sided pairs agree between MD, MC and VMMC (VMMC k=10 12 % above MD, 3.7 sigma by the block error, k=5 agrees: unresolved, possibly the stale `ext_potential` of non-members within a sweep, `VMMC_CPUBackend.cpp:1393-1399`; to be re-tested with more seeds). One-sided: MC behaves like half the stiffness, VMMC ignores most of the trap. A first attempt with r0 = 2 and dt = 0.005 crashed in MD (initial d = 5.47); the r0 = 5 runs above are the ones reported.
* **S2. `com` COMForce in MC/VMMC.** `_compute_coms(step)` recomputes the COMs only when `step != _last_step` (`COMForce.cpp:48-62`); in MC the step counter advances once per sweep of N moves, so the COM is stale within a sweep; and `potential()` returns the whole energy divided by `com_list.size()` for each `com_list` particle only (`:74-77`), not the energy change of one move. READ, not run. Correct in MD (one force evaluation per step).
* **S3. `meta_*` forces in MC/VMMC.** `potential()` returns `V / |p1a|` for mode-1 particles and 0 otherwise (`LTCOMTrap.cpp:110-113`, `LT2DCOMTrap.cpp:172`, `LTAtanCOMTrap.cpp:176`, `LTCOMAngleTrap.cpp:137`) and `V/(2 |pairs|)` per particle for coordination (`LTCoordination.cpp:155`): a bookkeeping share for the energy output, not a per-move energy. Also prints `off grid!` to stdout and silently uses zero force when the CV leaves `[xmin, xmax]` (`LTCOMTrap.cpp:71,101`). Use only in MD.
* **S4. Metadynamics forces on GPU with `CUDA_sort_every > 0`** are refused (OK, exception). A `meta_2D_com_trap` (or atan/angle) with `backend = CUDA` throws (`MD_CUDABackend.cu:223`), OK.
* **S5. Temperature reweighting constants.** `Histogram::read_interaction` sets the oxDNA2 branch only for `interaction_type == DNA2` (`Histogram.cpp:427-433`); every other model (RNA, RNA2, DNA3, NA, DNA2_nomesh) uses `STCK_*_OXDNA` = 1.3448/2.6568 (`Histogram.cpp:315-336`) whereas RNA has `RNA_STCK_BASE_EPS = 1.40206` (`rna_model.h:446`): `extrapolate_hist` of the shipped `RNA_DUPLEX_MELT` example is not exact. The same pattern in PT_VMMC (1.4).
* **S6. `meta_coordination` with `coordination_type = hb_cutoff` (the default)** uses a private copy of the HB function with `HYDR_EPS_OXDNA2` and DNA constants (`meta_utils.cpp:222-241, 285-330`), not the interaction's own term: wrong energy scale for RNA2 (sequence dependent), DNA3, and `btype sum == 3` as the Watson-Crick test. `switching_function` mode (`d0, r0, n` defaults 0.4, 0.5, 6; `meta_utils.cpp:143-150`) uses base-site distance via `int_centers[DNANucleotide::BASE]` (index 2 = RNA `BASE`, so geometrically fine for RNA) but the defaults are not calibrated for RNA. `LTCoordination` also refuses duplicated particle indices and distance OPs (`LTCoordination.cpp:35-45,67`), loud failure.
* **S7. Order-parameter file parsing**: range check `id1 > max_N` should be `>=` (`OrderParameters.cpp:414,425`); `twist` returns `twist / 2 * M_PI` (`:122`, should be `/(2*M_PI)`); a non-complementary HB pair is only a warning (`:419-426`); the HB test for `bond` is pair energy < -0.1, which cannot count G-U or noncanonical pairs unless HB energy is attractive enough.
* **S8. PT_VMMC**: README key `pt_attempt_every` is ignored (`pt_every` read, default 1000); stacking-T branches as in 1.4; temperature only.
* **S9. FFS_MD_CPU**: interaction types other than DNA/DNA2/DNA3/RNA/RNA2 silently get an incomplete energy (1.5); `action =` in the `ffs_file` is ignored.
* **S10. Unread input keys** are listed only in the log (`SimManager.cpp:41-47`), not as errors; unknown keys inside an external-force block are read by a separate parser, not verified whether they are reported.
* **S11. `OXPY_REMD/remd.py`** reports wrong exchange rate per rank (`rates[j] = exchange[0]/...`), no velocity rescale at swap (fine for Langevin/Anderson-type thermostats, not for `no`/`bussi` MD).

## 3. oxRNA3 patched engine vs master

Binary tree: `ringtail:<RINGTAIL_HOME>/oxRNA3_work_20261117/native_v11/` (not a git repo; CMake cache: CPU, `DOUBLE=ON`, no MPI, no Python, no CUDA; binary `build/bin/oxDNA` of 2026-11-17, 2.9 MB).
Patch source (READ ONLY): `<GITHUB>/oxRNA2/cpp/` = `oxrna3_state.patch` (v0, 571 lines), `oxrna3_v1.patch` (1364 lines), `oxrna3_v1_1.patch` (461 lines, the state lock), applied in this order (`docs/OXRNA3_V1_1_STATE_LOCK.md:211`); docs `docs/OXRNA3_V1_CPP.md`, `cpp/README.md`. The patches are `diff -ruN` against an oxDNA snapshot of **2026-10-12** (`oxrna3_v1.patch` header), not master.

Files the patches add or change (from `+++` headers): new `Backends/MCMoves/MCOxRNA3State.{h,cpp}`, new `Interactions/OxRNA3V1.{h,cpp}`; modified `MCMoves/MCRot.cpp`, `MCTras.cpp`, `MoveFactory.cpp`, `Backends/SimBackend.cpp`, `src/CMakeLists.txt`, `Interactions/BaseInteraction.h` (three no-op hooks `nonadditive_prepare/delta/finish`), `RNAInteraction2.{h,cpp}`, `Particles/BaseParticle.{h,cpp}`, `RNANucleotide.{h,cpp}`.
Measured `diff -rq master_src/src native_v11/src` (excluding pybind11): **90 differing paths**, most of which are version drift (master has `ANM*`, `NANM`, `SkewTrap`, edge lists, DRH CUDA, `CompressedFileHeader.h`, a changed `VMMC_CPUBackend`, `Histogram.cpp`, `ForceFactory.cpp`, LT meta files that the snapshot lacks or has in older form), not patch content. So the patched tree is an older oxDNA plus the oxRNA3 patch; forward-porting the three patches to master touches only the files listed above (HYPOTHESIS: they apply to master with small conflicts in `RNAInteraction2.*` and `MCRot/MCTras`; not tried).

What the patch adds: per-nucleotide internal state (`oxrna3_p`, `oxrna3_c`, set in `BaseParticle`), backbone-site shift, one-body energy, state-dependent v3/v5, O2' site, noncanonical-pose wells, contacts with occupancy saturation (non-pairwise, exact incremental energy hooks), state lock (v1.1). Params file via `oxrna3_params_file` and `oxrna3_state_file`, `oxrna3_verify`.

Compatibility with master features (from `docs/OXRNA3_V1_CPP.md:9-21,147-165` and `OXRNA3_V1_1_STATE_LOCK.md:20,138,165-171`, REPORTED; the `sim_type` refusal also visible in `oxrna3_v1.patch:1056-1058`):
* works: `sim_type = MC2` with moves `translation`, `rotation`, `oxrna3_state` (the only moves allowed while wells or contacts are active, `oxrna3_v1.patch:1065-1075`); one-body external forces and symmetric mutual traps through `p->ext_potential` (the state move also adds `ext_potential`, `MCOxRNA3State.cpp` in `oxrna3_state.patch:~60-90`); observables and `potential_energy` split.
* refused / cannot be combined: MD and CUDA (refuses `backend = CUDA`, `sim_type != MC2`), `FIRE`/`min`, VMMC and PT_VMMC (the v1 wells/contacts and the v1.1 lock are non-pairwise; VMMC builds clusters from pairwise energies and has no state moves), MC2 `VMMC` move with wells/contacts (error), `compute_energy_before = false`, junction weight `lam_cx`, ion terms. Hence **v1.1 cannot use VMMC**, umbrella `op_file` machinery (VMMC only), FFS_MD, metadynamics (MD-only) or REMD (oxpy MD). Window exchange or umbrella sampling for oxRNA3 would have to be implemented as MC2 moves/hooks (HYPOTHESIS, see 5-a).

## 4. Build and test

### 4.1 Build (CMake, `CMakeLists.txt:13-30`, `AGENTS.md`)

`cmake -S . -B build [-DCUDA=ON] [-DCUDA_DOUBLE=ON] [-DMPI=ON] [-DPython=ON] [-DDOUBLE=ON|OFF] [-DZSTD_ENABLED=ON] [-DG=ON] [-DNATIVE_COMPILATION=OFF] [-DLEGACY_CODE=ON]`; `make -j8`; with `-DPython=ON` also `make install` (oxpy + oat) or `-DOxpySystemInstall=1`. CUDA 13+ switches to C++17. MPI adds `PT_VMMC_CPUBackend.cpp`, `ParallelManager.cpp` and `oxDNA_mpi.cpp` (`src/CMakeLists.txt:252-264`). Output `build/bin/{oxDNA,DNAnalysis,confGenerator}`; the executable accepts only `oxDNA input_file` (no `--version`).
Measured on ringtail (CPU only, no MPI, no Python, `nice -n 19 make -j8`, 2026-12-28, load 10-40): configure + build **39 s** wall for all three executables; `master_src/` is a `git ls-files` rsync of the clone. CUDA build time not measured (no `nvcc` on ringtail PATH).

### 4.2 Existing builds (ringtail; check before building)

| path | CUDA | MPI | Python | note |
|---|---|---|---|---|
| `<RINGTAIL_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA` | off | off | off | **this lane, master f36f1f3a**, double |
| `<RINGTAIL_HOME>/odb/oxDNA/build/bin/oxDNA` | on | off | off | repo HEAD `75ae96f` (master, older), 2026-10-11 |
| `<RINGTAIL_HOME>/diff4/build/bin/oxDNA` | on | off | off | source `<RINGTAIL_HOME>/diff4/oxsrc`, 2026-12-13 |
| `<RINGTAIL_HOME>/cas9/ws49/build_*/bin/oxDNA` and `ws27/ws30/ws43` | on/off | off | off | cas9 workspaces, various commits |
| `<RINGTAIL_HOME>/odb/oxr3e/oxDNA_v1/build/bin/oxDNA` | off | off | off | oxRNA3 v1 patch build |
| `<RINGTAIL_HOME>/oxRNA3_work_20261117/native_v11/build/bin/oxDNA` | off | off | off | oxRNA3 v1.1 (MC2 only) |
Local: `<STORAGE>/oxsubho_ws76/bin/oxDNA` (not inspected), `oxDNA4` clone untouched. No `oxpy` import works locally or on ringtail (`python3 -c "import oxpy"` fails on both). Only `oxDNA_analysis_tools` 2.4.2 is installed on ringtail (`~/.local/lib/python3.12`), version differs from the master `analysis/` tree (not compared).
oxpy build attempts on ringtail (`-DPython=ON`): CMake `FindPython` fails (`patchlevel.h` not readable under `/usr/include/python3.13`, no `libpython3.13.so` link): MEASURED failure; workarounds not tried (venv/conda with headers, or build on sol/phx).

### 4.3 Tests (`test/`, `AGENTS.md`)

`test/TestSuite.py <list> <oxDNA> <level>` with `level` = `run` (smoke; `make test_run`) or `quick` (compare; `make test_quick`), folders in `test/test_folder_list.txt` (29 entries). Compare classes: `FileExists`, `DiffFiles`, `ColumnAverage` (reference value and tolerance), `ParticleIndex` (`test/howto.md`). References are regenerated with `test/PrepareCompareFiles.py`. Relevant folders:
* VMMC: `DNA/SSDNA15/VMMC`, `DNA/DSDNA8/VMMC`, `DNA/DSDNA8/VMMC_DNA2` (the last is not in the list file! MEASURED: `VMMC_DNA2` exists but only `DNA/DSDNA8/VMMC` is listed), 5e5 steps each, `ColumnAverage` of energy.
* FFS: `DNA/DSDNA8/FFS_MD` (`op.txt`, `conditions.txt`, 1e6 steps, never reaches `n_bonds >= 100`: it only tests the OP-aware force loop energy average).
* MC: `DNA/SSDNA15/MC`, `DNA/DSDNA8/MC`; MD and thermostat folders; `OXPY` (oxpy run vs reference, needs Python build); `FORCES/PARTICLE_INDEX` (index parsing of single-particle forces); `INPUT/SMART_INPUT`.
* **No tests** for umbrella sampling (`umbrella_sampling = 1`), external forces in MC/VMMC, `mutual_trap` physics, `meta_*` forces, PT_VMMC, `OXPY_REMD`, RNA FFS, or CUDA (`test/CUDA/NA` exists; not in the list).
Smoke runs (MEASURED, ringtail, `steps = 2000` substituted into `quick_input`, exit 0, energies sensible): `DNA/DSDNA8/{MD, MC, VMMC, VMMC_DNA2, FFS_MD}` (0.1-1.0 s each). The full `quick` level (5e5-1e6 steps) was **not** run here.
Python side: `analysis/tests/test_cli/` (pytest; needs `make install`), `python examples/OXPY/run.py`.

## 5. Gaps and smallest changes

For each: what exists, minimal change, test (with a negative control, per COMMON.md rule 1).

**(a) In-dynamics restrained umbrella sampling with window exchange along structure-derived coordinates.**
Exists: independent windows with MBAR/WHAM (`ipy_oxdna/umbrella`, `pymbar_analysis.py`, `wham_analysis.py`), VMMC weights-based sampling, temperature exchange only (1.4, 1.10). No window exchange in MD or MC. Coordinates available as restraints: distance (`mutual_trap`, `com`, `meta_com_trap`), `meta_coordination` pair-count (CPU+CUDA), via the grid forces any smooth function of the CV (1-D grids, a quadratic `potential_grid` gives a harmonic window).
Smallest change (HYPOTHESIS): (i) new oxpy driver `examples/OXPY_UMBREX/umbrella_rex.py` modelled on `OXPY_REMD/remd.py`: each rank owns one window; after `manager.run(n)` neighbour ranks exchange **parameters** (new `stiff`/`pos0` or `potential_grid`), not configurations, accepting with `min(1, exp(-beta[U_i(x_j)+U_j(x_i)-U_i(x_i)-U_j(x_j)]))`, with CV values `s_i, s_j` read from an observable and the restraint energy evaluated analytically (harmonic) or from the grid; parameter pushes work on CUDA because `run()` triggers `apply_changes_to_simulation_data` (MD_CUDABackend.cu:314,708); (ii) bind `MutualTrap` (`r0`, `ref_particle`, `rate`) in `src/oxpy/bindings_includes/Forces/MutualTrap.h` + `bindings.cpp` registration, exposing `MutualTrap::_r0` (`MutualTrap.h:20`) and `_p_ptr` for plain distance windows; (iii) for MC (RNA oxRNA3 MC2 engine) add a Hamiltonian-exchange variant of `PT_VMMC_CPUBackend::sim_step` (`:372-380`): extend the existing `exp((b1-b2)...)` ext-energy factor to per-replica external-force files (needs MPI).
Tests: 1-D toy with analytic PMF (two non-interacting particles + grid or `lowdim_trap`; stationary p(x) known), exchange acceptance symmetric under swap; negative control: wrong acceptance rule (sign flip) must distort the occupancy of windows beyond the error; detailed-balance check by counting i->j and j->i swaps; cross-check with independent windows + MBAR.

**(b) FFS for RNA hairpin/kissing-loop folding.**
Exists: CPU FFS force loop includes RNA/RNA2 terms by shared enum, CUDA FFS has RNA HB/distance precalc kernels, OXPY_FFS (DNA2 example) with reference numbers. Missing: any RNA regression test/example; hairpin OP definition; `ffs_file` semantics (stop on first of OR-ed conditions) must be mirrored by driver; python2-era legacy scripts. Silent hazard: interactions outside DNA/RNA family (S9). OP: stem bond count (`bond`) and loop `mindistance`; `HB_CUTOFF -0.1`; G-U pairs cannot be bond pairs by the btype warning only.
Smallest change: add `test/RNA/FFS_MD_RNA2` (run level: 8-bp RNA2 duplex or 1KIS stem, `op.txt` with bonds, conditions never met) and an RNA2 variant of `examples/OXPY_FFS/example/input` (`interaction_type = RNA2`, `salt_concentration`, topology of an RNA hairpin); make `pair_interaction_nonbonded_DNA_with_op` throw for unsupported interactions. Tests: flux from the unbiased duplex melting at a temperature where VMMC gives an independent answer (VMMC `RNA_DUPLEX_MELT` association free energy); negative control: interface in a basin must give zero crossings.

**(c) Well-tempered metadynamics / OPES with base-pair-count and loop-distance CVs.**
Exists: well-tempered metadynamics (multi-walker, grid bias) for 1-D/2-D COM distances, atan ratio, angle, continuous coordination (switching function or HB-energy cutoff). Missing: OPES; 2-D (coordination, distance) CV; RNA-correct HB term; MC support.
Smallest changes: (1) in `src/Forces/Metadynamics/meta_utils.cpp:127-168` make the `HB_ENERGY` mode call the active interaction's `HYDROGEN_BONDING` function (the cached `HB_function` pointer already exists at `:137`, unused) and route `LTCoordination::force/torque` to the existing numeric `_dcoord_dpos()/_dcoord_dtheta()` (`LTCoordination.cpp:169-215`, currently defined but not called) for that mode: RNA2/DNA3-correct coordination, CPU only; test: finite-difference force check, `thermostat = no` energy conservation (AGENTS.md rule), counts equal `hb_list` on an RNA2 duplex; (2) OPES as a Python deposition class in `examples/METADYNAMICS/` (new `opes_interface.py` reusing `metad_interface.py` walkers, kernel merging, updating `potential_grid`), no C++; test: 1-D double well via grid bias, compare to analytic PMF; negative control: bias factor 1 (no tempering) must not converge; (3) 2-D (coordination x distance): add a `meta_2D_*` force mixing the two CV evaluators (new class next to `LT2DCOMTrap.cpp`), CPU first.

**(d) Many short runs + MSM with adaptive sampling.**
Exists: `oxpy` can launch short independent runs (`OxpyManager`, `seed`, `conf_file`), `oat` has clustering/PCA/contact maps (deps: numpy, sklearn, scipy, matplotlib, zstandard). No MSM estimator, no implied-timescale/Chapman-Kolmogorov tools, no adaptive-sampling driver in master or `ipy_oxdna`.
Smallest change: stand-alone python package under our branch (`utils/enh_msm/` or oat-conformant module) with numpy/scipy only: discretise CV/RMSD features, count matrix (lag tau), reversible MLE, implied timescales, CK test, PCCA-free two-state reporting; adaptive driver = Python loop that picks start states by inverse count (least-counts), launches oxpy/`oxDNA` runs (CPU or CUDA MPS), appends trajectories. Tests: synthetic Markov chain with known `T` (recovers eigenvalues, ITS flat in lag); negative control: non-Markovian two-state chain (too short lag) fails the CK test.

**(e) Equilibrium diagnostics.**
Exists: `pymbar_analysis._subsample_correlated_data` and convergence curves (ipy_oxdna), `histogram` outputs; nothing generic in oat or the engine. Required by the programme: two-sided convergence, replica agreement, ESS, MBAR/WHAM cross-check, committor/detailed-balance.
Smallest change: `diagnostics.py` (numpy/scipy only): integrated autocorrelation time (Sokal window) and ESS, block bootstrap, split-R-hat across seeds/starts, KS/JSD between folded-start and unfolded-start CV histograms, WHAM wrapper with MBAR cross-check, detailed-balance residual from count matrices, committor histogram flatness from shooting runs (driver reuses `OXPY_FFS/scripts/ffs_utils.py` seeds). Tests: AR(1) with known tau (ESS), double-well Langevin with analytic distribution; negative control: a chain stuck in one well must be flagged by R-hat/two-sided test.

## 6. Benchmark systems with known answers (ready to run, small)

| id | system | inputs | observable / known answer | status |
|---|---|---|---|---|
| B1 | DNA 8-bp duplex melting, VMMC umbrella, extrapolate to temperatures | `examples/VMMC_MELTING/{input,op.txt,wfile.txt,seq.txt,prova.top,init.dat}` | melting temperature from `last_hist.dat` vs nearest-neighbour (SantaLucia/NUPACK) for the same strand concentration; weights file is a precomputed flat-histogram guess | smoke MEASURED (3000 steps); full run not done; reference Tm not stored in the example |
| B2 | RNA 8-mer melting (oxRNA), VMMC | `examples/RNA_DUPLEX_MELT/` (`estimate_Tm.py last_hist.dat`) | Tm via script with the finite-size correction described in its README; for RNA2 add `salt_concentration` | smoke MEASURED RNA and RNA2; extrapolation constants caveat S5 |
| B3 | DNA 18-nt hairpin (6-bp stem, 6-nt loop) 334 K, VMMC, no restraint | `examples/HAIRPIN/{input,initial.top,initial.conf}` | folded fraction histogram of hb energy (`HAIRPIN/DOCS/hairpin.pdf`, REPORTED plots; no number in the repo); with `hairpin_forces.dat` mutual traps always folded | input present, not run |
| B4 | DNA hairpin closing / duplex association by FFS | `examples/HAIRPIN_CLOSING_TIME/{input,ffs.txt,op.txt}` (FFS_MD, 0 C, 8 bonds), `examples/FFS_example/FFS/*`, `examples/OXPY_FFS/example/` | REPORTED reference: flux 1.478e-6, P = 0.01942/0.1687/0.3074/0.001535, rate 2.285e-12 per step (`examples/OXPY_FFS/README.md`, `ffs_reference_results.dat`) | not run; python2 scripts in `FFS_example`, oxpy ones need oxpy |
| B5 | restrained ssDNA end-to-end distance (harmonic window) | `<WORK>/recon/traptest/*.in`, `test/DNA/SSDNA15` | `var(d) = kT/k` (0.010 for k=10, kT=0.1 at 300K) for symmetric traps; used as negative control for S1 | MEASURED (2.3) |
| B6 | DNA 6-bp duplex metadynamics (coordination CV) | `examples/METADYNAMICS/DS6/{base,locs.meta,metad_details.toml}` | free-energy profile of the coordination number, REPORTED in README; second case `SINGLE_HELIX_BENDING/final_free_energy.dat` (reference profile, bending free energy vs distance) | needs oxpy; not run |
| B7 | PT_VMMC on a DNA duplex, 4 temperatures | `examples/PARALLEL_TEMPERING/{inputPT,generated.top,formed.dat0..3}` | duplex fraction vs T; swap rates; needs MPI | not buildable here |
| B8 | 2-state toy with analytic answer (**to be built**) | two non-interacting `LJ`-type particles (or two nucleotides at large separation) with a user-supplied double-well `potential_grid` on a `meta_com_trap` | stationary `p(d) ~ d^2 exp(-V(d)/kT)`, Kramers rates by FFS/MSM, analytic WHAM; use for window exchange, FFS, MSM, OPES validation | HYPOTHESIS, not implemented |
| B9 | harmonic restraint of an RNA hairpin end-to-end distance | same as B5 with `RNA2` topology (`examples/PSEUDOKNOT`, or 1KIS/1L2X from the oxRNA lanes) | `var(d)` vs `kT/k` after subtracting the chain stiffness measured at the free end | HYPOTHESIS |
| B10 | `DNA/DSDNA8/*` suite | `test/DNA/DSDNA8/{MD,MC,VMMC,VMMC_DNA2,FFS_MD}/quick_input`, `dsdna8.top`, `init.dat` | energy averages in `quick_compare` (e.g. VMMC mean -1.3797 +- 0.01) | smoke MEASURED; quick level not run |

## 7. Go/no-go notes for lanes (recon-level)

* Use `<RINGTAIL_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA` (master, double, CPU) for CPU runs; do not rebuild for CPU-only lanes. oxpy- and MPI-dependent lanes need a build elsewhere first (sol/phx modules not verified; on sol/phx remember the compute-node-only rule).
* Any restraint on two particles in MC/VMMC must be a symmetric `mutual_trap` pair (two entries); never `com`/`meta_*` in MC/VMMC; verify with the B5 variance test before using a new restraint.
* For RNA CVs use `switching_function` coordination or distance CVs; do not use `hb_cutoff` with RNA2/DNA3 until the model-agnostic HB route (5-c) exists; do not use `extrapolate_hist` or PT_VMMC for RNA/DNA3 without a check of the stacking constants.
* oxRNA3 v1/v1.1 sampling = MC2 only, so umbrella or exchange designs for oxRNA3 must be implemented in MC2 (own moves or a driver over single-run MC2 chunks).
* Cleanup state: ringtail `~/oxdna_enh_recon/` holds `master_src/` (80 MB), `build_cpu/`, `smoke/`, `traptest/` (small); nothing running; no job started on sol/phx/goldfinch.
