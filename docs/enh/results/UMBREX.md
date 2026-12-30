Saved by the lead from the lane agent report (agent write refused). Lead spot-check: L1a numbers re-read from l1a/l1a_compare.json (max dF 0.118/0.111 kT, acceptance median 0.388/0.402, min 0.37/0.36) match.
# REPORT lane UMBREX (oxDNA-ENH): restrained umbrella sampling with window exchange

Written 2026-12-29. Branch `enh/umbrella-exchange` (worktree `<WORKTREES>/umbrella-exchange`, from master f36f1f3a; master untouched, nothing pushed).
Author of all commits: SubhajitRoyPartho, no attribution lines. Tags: MEASURED = computed by this lane from raw files; REPORTED = taken from a document; HYPOTHESIS = not tested.

## 0. Headline

1. Window-exchange umbrella sampling now exists for oxDNA MD as a C++ program, `oxDNA_umbrex` (MPI, one rank per window, CPU and CUDA backends, restartable, no oxpy at run time), validated against a Python reference oracle and against analytic answers. It passes its toy, negative-control, detailed-balance and known-answer controls (section 2).
2. Known-answer control on a real model (L1a, DNA ssDNA 15-mer end-to-end distance, 16 windows): exchange PMF agrees with the unbiased MD histogram within 0.12 kT (max, bins 3.1-6.9 su) for both independent seed pools, with independent windows within 0.16 kT, MBAR vs WHAM <= 0.5 kT where F < 4 kT (0.42-0.65 kT over all bins with F < 8 kT); swap acceptance median 0.39-0.40, minimum 0.36-0.37.
3. RNA2 kissing complex 1KIS: **no equilibrium free energy of docking can be reported**. With a single-pair restraint (L2) and with a joint restraint of the six PDB kissing pairs (L2b) the docked and the undocked replicas do not exchange across the docking step (swap acceptance 0.00-0.07 across it, no round trip), the sets started from the two sides disagree (E1 fails), and a second slow coordinate, hairpin-stem formation, separates two docked states (native: stem 10, kiss 6; non-native loop-loop helix with melted stems: stem 0, kiss 6). The honest result is "r (and the mean kissing distance) are not sufficient coordinates for stock oxRNA2 at 310 K"; E7 (committor) was not tested (section 5).
4. Performance (section 4): 8 windows of a 32-nucleotide RNA system share one V100 with 89 % parallel efficiency under MPS (84 % for 12); the exchange costs 20 microseconds per block on CPU and 0.35-3.5 ms per window change on GPU; the dominant GPU overhead is the host copy of the configuration at the end of a block (4.7 ms for 1,000 particles, 34 ms for 8,000). For 32 nucleotides one CPU core (1.2e4 steps/s) is worth more than one GPU process (5e3 steps/s), at 8,000 particles one GPU process is 39 times faster than one core.
5. Bugs found on the way (section 6), among them a silent one in my own monitor code (wrong a1 vector) that invalidated the first L2 monitor columns, and two properties of existing code: CUDA `meta_com_trap` does not use the minimum image, and `master` does not compile with `-DMPI=ON`.

## 1. What was delivered (files, commits)

| item | where |
|---|---|
| exchange rule, restartable driver, symmetric-trap helpers, analytic toy (Python reference oracle) | `examples/OXPY_UMBREX/umbrex_core.py`, `test_umbrex_core.py` (17 tests, ~40 s) |
| oxpy driver (MD, MPI or process back end) | `examples/OXPY_UMBREX/umbrella_rex.py` |
| oxpy binding of `MutualTrap` (r0, stiff, rate, stiff_rate, PBC, ref_particle, particle_id, ref_particle_id) | `src/oxpy/bindings_includes/Forces/MutualTrap.h`, exported from `BaseForce.h` (the repository's place for the forces submodule), accessor in `src/Forces/MutualTrap.h`, docs entry, test `test/OXPY_UMBREX` |
| C++ production tool `oxDNA_umbrex` (MPI, one rank per window, CPU and CUDA MD, restartable, SIGTERM-safe) | `src/Managers/UmbrellaExchangeManager.{h,cpp}`, `src/oxDNA_umbrex.cpp`, `src/Utilities/UmbrellaExchange.{h,cpp}`, `src/CMakeLists.txt` |
| C++ unit tests (`make test_umbrex`, 449 checks) | `test/UMBREX/umbrex_selftest.cpp` |
| analysis (numpy/scipy): WHAM (dual solver), MBAR, overlap, bootstrap, gates E1-E8, standard state, bound-state populations, unimolecular folding | `umbrex_analysis.py`, `analyze_umbrex.py`, `analyze_rung.py` |
| helpers: pool seeds, engine toy, B5 and RNA rung generators, monitor regression check | `make_pool_seeds.py`, `toy/`, `b5_ssdna/`, `make_rna_rung.py`, `check_monitors.py` |
| docs page | `docs/source/umbrex.md` |
| protocol and go/no-go, committed before the production data of each rung; amendments A1-A8 dated | `examples/OXPY_UMBREX/PROTOCOL_umbrex.md`, `GO_NOGO_umbrex.md` |
| compile fix needed for `-DMPI=ON` (PT_VMMC `strcat` on `std::string`; patch 0001 of lane ENV) | `src/Backends/PT_VMMC_CPUBackend.cpp` |

Lane directory (scripts, run copies, benchmarks): `<WORK>/umbrex/`; run directories on phx: `/scratch/$USER/oxdna_enh/umbrex/runs/`; builds: `/scratch/$USER/oxdna_enh/umbrex/install/{cpu,cuda,mpi,mpi_joint,mpicuda}` (the first two are oxpy builds of the branch).

## 2. P1: method validation (Python reference oracle and engine)

* Method (fixed before data): one replica per harmonic window on a distance, swap probability min(1, exp(-Delta)), Delta = beta[U_a(s_j)+U_b(s_i)-U_a(s_i)-U_b(s_j)], adjacent pairs with alternating parity, parameters exchanged (r0, stiff), configurations stay; decisions taken identically by all ranks from a stateless stream seeded by (seed, block). The restraint is always a symmetric pair of `mutual_trap` entries (one-sided traps are refused: RECON 2.3 S1).
* Pure-Python toy (F = 3(s^2-1)^2 kT, 9 windows, z = spacing sqrt(beta k) = 1.41): per-window mean chi2 < 35 (limit), MBAR and WHAM PMF within 0.35 kT of analytic, MBAR vs WHAM < 0.5 kT, f_k within 0.15 kT, exchange vs independent windows consistent, acceptance median > 0.2, min > 0.05, round trips >= 2 (all in `test_umbrex_core.py`, PASS). Detailed balance of the swap kernel counted on exact joint-state draws (200,000): max |z| of (N(x,y) - N(y,x))/sqrt(N(x,y)+N(y,x)) 2.54 (C++, limit 4). **Negative control** (sign-flipped acceptance): per-window chi2 120 vs 7.6 (Python), 100 vs 6 (C++), max |z| 7.6-7.9, detailed-balance max |z| 221 (limit 8), swap acceptance of the wrong rule is higher (0.87-0.95 against 0.23-0.70), so it cannot be seen from the acceptance. Restart is bit-exact (Python toy) and resume refuses changed windows.
* Engine tests (phx, CPU MD, Python/oxpy driver, then the C++ tool): G5 variance of one fixed window on the ssDNA 15-mer (k = 10, kT = 0.1): var(d) 0.01040, 0.01017, 0.01028 (3 seeds, 20-block bootstrap error 0.0002), expected 0.0100; G6 energy conservation with the trap pair (thermostat `no`): drift +0.0033 per 1e5 steps with the trap against -0.0016 without, both below the noise sd 0.005; restart in the engine: 40 -> 80 blocks, series contiguous, one replica per window in every block, garbage row removed (Python and C++ tool).
* Engine toy with an analytic answer (two non-interacting LJ particles, double-well `meta_com_trap`, barrier 6 kT, 12 windows, 4000 blocks x 2000 steps): Python driver: chi2 10.5 (limit 41.4), PMF max dF 0.077 kT, acceptance median 0.48 min 0.11, >= 5 round trips; **C++ tool: chi2 4.2, PMF 0.043 kT, WHAM 0.073, acceptance median 0.49 min 0.12, >= 3 round trips, 77 s wall for 12 x 8e6 steps**; independent windows (same engine) chi2 6.9; sign-flipped rule chi2 7461 (max |z| 50.5), detected. Barrier chosen from pure-Python surrogates so that the toy is sensitive (2.5 kT is not: chi2 19 vs 11).
* CUDA (V100, mixed precision): restraint-only toy (windows alone, analytic d^2 exp(-beta U_w)): chi2 1.8 (max |z| 0.77), variances within 10 %, acceptance 0.32 flat as predicted (z = 1.39): the new r0/stiff reach the GPU. The same toy with the user potential FAILS on CUDA (chi2 481, window means off by up to 0.15 su): the CUDA `LTCOMTrap` kernel (`CUDA_MD.cuh`, case `CUDA_LR_COM_TRAP`) takes the raw position difference without minimum image although the force has a `PBC` key (the CPU class uses the box); not experimentally isolated, the restraint-only run is clean. Not a problem of this lane's code; reported here because it affects the metadynamics forces.
* Swap identity <exp(-Delta)> = 1: per pair too noisy to use as a detector (2 of 6 seeds of the correct rule have a pair below 0.7); informational only (PROTOCOL A3).

## 3. P2: C++ port

* Design: `umbrex::` namespace (`UmbrellaExchange.{h,cpp}`: windows, rule, stateless stream, stats, exchange step, trap text; no MPI) and `UmbrellaExchangeManager` (subclass of `ParallelManager`: reads `umbrex_*` keys, writes the symmetric restraint through the existing force factory, runs the existing MD backend in blocks, measures the distance(s), all-gathers a few doubles, changes `_r0/_stiff` of the C++ `MutualTrap` objects and calls the existing `apply_changes_to_simulation_data()`; checkpoints, truncation of series on restart, agreed stop by `MPI_Allreduce`). Joint restraint of several pairs (`umbrex_pairs`), optional ramp of the centre (`umbrex_ramp_blocks`), pair-count/distance monitors, per-block timing file.
* Acceptance against the oracle: deterministic numbers identical (reference deltas and acceptance probabilities agree to 1e-12, including the joint restraint); statistical checks pass with the same thresholds (section 2); the random stream differs (splitmix64 vs numpy), so trajectories are statistically equivalent, not bit-equal. The negative controls still detect the wrong rule in the C++ build.
* Remaining Python: analysis (WHAM/MBAR, gates), the oracle, seed/rung generators; the C++ analysis tool is the DIAG lane's.
* Build: `cmake -DMPI=ON [-DCUDA=ON] -DNATIVE_COMPILATION=OFF ..; make oxDNA_umbrex umbrex_selftest` (phx recipe: `<WORK>/umbrex/scripts/build_umbrex_mpi.sh mpi|mpicuda`). Run: `mpirun -n <windows> oxDNA_umbrex input` (`docs/source/umbrex.md`).

## 4. P3: performance (short benchmarks only; phx, 2026-12-28/29; raw logs in `<WORK>/umbrex/bench/results/`)

Where the time goes (per-rank timers written by the tool, `timing_rank<r>.txt`): MD steps, GPU->host copy, measurement, wait for the other ranks plus exchange, host->GPU copy of the new window, checkpoints.

| system | backend | ranks (windows) | wall / 60 blocks | note |
|---|---|---|---|---|
| 1KIS 32 nt, 2,000-step blocks | 1 CPU core | 1 / 4 / 8 / 12 | 10.7 / 11.3 / 11.6 / 12.7 s | ~1.2e4 steps/s per core (incl. 1.5 s start-up); efficiency 84 % at 12 |
| 1KIS 32 nt | V100, MPS | 1 / 2 / 4 / 8 / 12 | 22.8 / 22.8 / 23.3 / 25.6 / 27.0 s | 5.4e3 steps/s per process; parallel efficiency (MD time) 100 / 100 / 93 / 89 %, by wall 89 / 84 % at 8 / 12 |
| 1KIS 32 nt | V100, MPS, 12 CPU cores | 16 | 48.2 s | CPU- and GPU-saturated: no gain beyond ~12 |
| 1KIS 32 nt | V100, no MPS (first try, MPS daemon had not attached) | 1 / 2 / 4 / 8 / 16 | 24 / 85 / 162 / 309 / 559 s (MD time) | time slicing: aggregate throughput does not grow |
| LJ 1,000 particles, 500-step blocks | CPU 1 core / V100 | 1 | 19.1 / 2.14 s | GPU 9x; GPU->host copy 4.7 ms per block (13 %) |
| LJ 8,000 particles | CPU 1 core / V100 | 1 | 165.7 / 4.22 s | GPU 39x; copy 34 ms per block (48 % of a 500-step block, ~12 % of a 2,000-step block) |
| LJ 8,000 | V100 MPS, 4 windows | 4 | CPU 177.9 / GPU 5.59 s | window changes: 3.5 ms each on the GPU |

* The exchange stage (all-gather of a few doubles, arithmetic) costs 14-20 microseconds per block on CPU (toy, 12 ranks, 1,000 blocks of 200 steps: 0.92 s total of which 0.90 s are MD). Python/oxpy prototype for the same job: 4.3 s wall (start-up of 12 processes and oxpy dominates) against 1.8 s for the C++ tool.
* Window parameters reach the GPU through `apply_changes_to_simulation_data()`: 0.06-0.09 ms per change for 32 particles, 0.35 ms at 1,000, 3.5 ms at 8,000 (includes the host->device copy of the configuration, which that function always does). It is not a bottleneck. The measurable overhead is the GPU->host copy at the end of each block (needed for the distance); an optimisation (copy only the restrained particles) was not done: at the block lengths used here (2,000-5,000 steps) it is below 15 %.
* Window count per GPU: for a few tens of particles 8-12 windows per V100 under MPS (work is launch-bound, ranks interleave); a single V100 process is slower than one CPU core below ~500 particles, so small systems should run on CPU cores; at 1,000-8,000 particles 4 windows per GPU already fill it. Cost per window measured: ssDNA 15-mer 2e7 steps in 7.8 min on 16 cores of a loaded node (2.6e4 steps/s per rank, 0.13 core-h per window); 1KIS 1.84e7 steps, about 0.5-0.6 core-h per window, or 0.1 GPU-h per window with 12 windows per V100.
* Gotchas: the MPS pipe directory must be on a node-local disk (a socket on BeeGFS never connected), the MPS variables must be passed with `mpirun -x`, and the output prefix is prepended to `trajectory_file` (so `/dev/null` fails).

## 5. Application ladder (all numbers MEASURED from the raw series; thresholds of PROTOCOL section 3)

### L1a: DNA ssDNA 15-mer end-to-end distance (known-answer control on a real model) - PASS
16 windows 3.0-9.0 step 0.4, k = 1.0 (beta k = 10, z = 1.26), 4,000 blocks x 5,000 steps (200 without exchange), T = 300 K, `john`. Pilot (600 blocks per pool): acceptance median 0.39 / 0.41, no adaptation. Production, two independent unbiased seed pools A and B, exchange and independent windows:
* swap acceptance median 0.39 (A) / 0.40 (B), minimum 0.37 / 0.36; CV-space round trips 2-7 per replica; neighbour overlap >= 0.16.
* E1 (A vs B per window): 16/16 windows, KS <= 0.04. E3 ESS >= 2,200 per window. E4 pass. E5: halves 0.21 / 0.37 kT, WHAM vs MBAR <= 0.5 kT for F < 4 kT, overlap pass. E2: set B pass, set A fails in one window (drift |z| = 2.75, limit 2).
* E9: PMF vs the unbiased MD histogram (two runs of 1e8 steps, bins [3.1, 6.9] with >= 200 effective counts): max |dF| 0.12 kT (A), 0.11 kT (B), rms 0.06; A vs B 0.11 kT; exchange vs independent windows <= 0.16 kT. (The unbiased distribution spans 0.46-8.9 su, mean 4.62; windows 3.0-9.0 cover the upper part, as fixed in the protocol.)
* Window 15 (c = 9.0) sits 0.5 su below its centre (chain near full extension); the pilot rule did not trigger.

### L2: RNA2 kissing complex 1KIS, restraint r = d(7, 24) - INCONCLUSIVE (E1, E8 fail)
310.15 K, 0.125 M, box 80 su, 16 windows c = 1.2 + j (k = 1.5 kT/su^2, z = 1.22), seeds from the common pool of the R2 data (A: native-start finals, B: unfolded-start finals), 9,200 blocks x 2,000 steps per set; sets A1, B1, B2 rerun with the fixed monitors (A2 only as CV series from the first run, whose CV, windows, swaps and energies were not affected by the monitor bug).
* Pilot rule (set A1, blocks 200-1200): acceptance median 0.40, minimum 0.07 (pair 1-2): no adaptation triggered.
* The docked and the undocked replicas do not exchange across the docking step: swap acceptance of the pair at the step 0.02-0.07 in A1, A2, B1 (B2: 0.37-0.5, because it never docks), CV-space round trips 0-6 in A1, 0 in B1, 12-31 in B2 (all in the undocked branch).
* Window content (post burn-in): A1 windows 0-1 at r = 1.21-1.26 with kiss 5.97/5.82 and stem 10 (native docked) while windows 2.. are undocked with both stems intact (stem 10); B1 windows 0-2 at r = 1.21-1.24 with kiss 5.9-6.0 and stem 0-0.1 (non-native loop-loop helix with melted stems), windows >= 3 undocked with stem 5.3-5.8; B2 never docks (kiss 0 in all 16 windows, <r> = 2.70, 3.32, 4.02 in windows 0-2, stem ~6 -> 5).
* E1: window 2 differs between A1 and B1 (KS 0.96); r alone hides that windows 0-1 contain different structures (native docked vs loop-loop helix). The free energies computed from these sets (A1: dG_std -4.7 kT with P_bound 0.017; B1, B2: no bound sample) are NOT estimates of anything and are not reported as results.
* Reading: at 310 K and in the stock model the docked state is stable under the restraint (it resists a pull to c = 2.2-2.7), the undocked replicas cannot reach it by a distance restraint of one pair (R2's hypothesis: loop orientation/registry), and the hairpin stems are a second slow coordinate (B sets: one stem partially melted for the whole run).

### L2b: joint restraint of the six PDB kissing pairs - INCONCLUSIVE (E1, E8 fail)
U_w = k_w sum_i (d_i - c_w)^2 / 2 over the six pairs, 16 windows (7 at spacing 0.5 with 6 kT/su^2 on the mean, 9 at spacing 1.0 with 1.5), 100-block ramp of the centre, sets A1 A2 B1 B2.
* The loops dock when the restraint pulls all six pairs: windows 0-3 (A1) / 0-4 (A2, B1) / 0-1 (B2) are docked (kiss 6.0). In A1 and A2 the stems are intact (stem 10, native docked), in B1 and B2 the docked windows are the non-native loop-loop helix (stem 0, kiss 6; B seeds start from the R2 Q = 14 configuration) and the other windows have stem 7.4-7.9.
* The docking step is not crossed in A1 and B1 (pair acceptance across it 0.01 and 0.00, CV-space round trips 0), only rarely in B2 (0.14, between the non-native docked and the undocked windows), and is crossed in A2 (windows 5-7 contain mixed docked/undocked replicas, kiss 1.5-4.4, pair acceptances 0.61, 0.16, 0.08, 0.27). From A2 alone: bound fraction 1.00 of the sampled range, dG_box -5.6 kT (95 % interval from block bootstrap -19.96 to -16.2 for dG_std, halves -18.0 / -18.5), dG_std -17.8 kT (the standard-state term for the 80 su box is -12.16 kT: V_box = 5.12e5 su^3, V0 = 2.687 su^3); A1: -9.3 kT; B1, B2: none. Spread of the sets > 8 kT: the cell fails (E1, E8), so the A2 number is an observation, not a result. The tail check (set A1: free density per su^3 in the three shells of 10.2-13.2 su: 2.12e-5, 2.09e-5, 2.10e-5) supports the assumption used for the standard-state term.
* Reading: with the restraint on the kissing pairs the native docked state is reached from the docked side; from the undocked side the stems are not formed (stem 5-8 of 10) and the loops dock into the non-native helix instead. A 2-D restraint (kissing distance x stem count) or tempering is needed for equilibrium weights; E7 (committor) was not run.

### L3a: 1L2X pseudoknot, restraint r = d(9, 25) (middle S2 pair), 10 windows - INCONCLUSIVE (E1 fails in 0 of 10 windows)
Windows c = 1.2 .. 10.2 (k = 1.5 kT/su^2), seeds = stock-relaxed (min + MD with `max_backbone_force`) final configurations of the R2 unreleased-parameter sets, 100-block ramp, sets A1 A2 B1 B2. Monitors s1 (5 native S1 pairs), s2 (3 S2 pairs). Folded = s1 >= 4 and s2 >= 2 (variants (3,1), (5,3)).
* S1 is formed in every window of A1, A2 and (from window 2) B2 (4.87-4.99 of 5); S2 exists only at r < ~2: s2 = 2.8-3.0 in windows 0-1 (c = 1.2, 2.2: <r> 1.2-1.3 and 3.3) and 0.07-0.17 at window 1-2, 0.0 beyond, in all four sets.
* The content of window 0 differs between the sets: A1 both stems (s1 4.66, s2 2.85), A2 S2 only (s1 0.29, s2 2.82), B1 S2 only and S1 mostly melted in all windows (s1 0.0-2.3), B2 S2 only in windows 0-1. The state "folded" is seen in one window of one set (P = 0.5 %: dG(S2 formed) = +5.3 kT, bootstrap 5.31-5.40, halves 5.35 / 5.30); A2, B1, B2 have no folded sample. No estimate is reported (E1 fraction 0; replica 0 of A1 and A2 never leaves window 0: window-space round trips 0).
* Exchange itself works (acceptance 0.28-0.57, 9-17 window-space round trips per replica in A sets; B1 0.05-0.08 at the S2 step) and the pilot rule did not trigger; windows >= 7 sit up to 1.7 su below their centre (chain length limit); E5 halves fail for B1, E2 fails for A1, A2, B2.

### L3b: 2KOC UUCG hairpin, restraint r = d(0, 13), 10 windows - INCONCLUSIVE (E1 fraction 0.30)
Fixture from the PDB (model 1, oat conversion, min + MD relaxation, stem 5/5). Folded = stem >= 4 of 5 (variants 3, 5); unimolecular, so no standard-state term. Seeds: unbiased 310 K frames (A, all folded) and 400 K frames (B).
* dG_fold per set (bootstrap 95 %, halves): A1 -6.7 kT (-7.8 .. -6.6; -15.4 / -6.4), A2 -5.3 (-5.8 .. -5.2; -6.2 / -4.9), B1 -2.5 (-3.6 .. -2.3; -2.8 / -2.4), B2 +0.08 (-0.10 .. -0.04; +0.11 / -0.08): spread 6.8 kT, no common value.
* Cause: the sets differ per window (KS 0.93-1.0 in windows 3-8 between A and B): in A the windows up to c = 7.2 keep 4 of 5 stem pairs at <r> = 2.9-4.0 (terminal pair open, the rest bound), in B the stem is completely melted from window 3 (stem 0.0) and does not re-form in 1.8e7 steps; A windows track their centre poorly (deviation up to 4.2 su: the folded hairpin is not stretched by k = 1.5 kT/su^2). E5 (halves) fails in A1 and A2, E2 fails, E8 round trips in r-space fail except B2.
* Reading: end-to-end distance with these windows does not connect the folded and melted stem within the run; stem nucleation is the slow step (HYPOTHESIS: needs stiffer, denser windows near r = 2-4 or a stem-pair coordinate).

### What the ladder says about the questions of the brief
* Known-answer rungs (toy, engine toy on CPU and CUDA, ssDNA 15-mer): the method reproduces the answer and detects a wrong rule. 
* RNA structures (1KIS, 1L2X, 2KOC): none of the four-set cells converged: in every structure the sets started from the two sides keep their own state (docked / undocked, S2 present / absent, stem formed / melted) over 1.8e7 MD steps per window although the replicas exchange freely inside each state. So the question "is the docked/native state the equilibrium state of stock oxRNA2" is NOT answered by this lane; what is measured is that distance restraints (one pair, six pairs jointly, hairpin ends) are not sufficient coordinates for these systems and that a stem-formation coordinate has to be added (2-D windows or tempering). E7 (committor) was not run.

## 6. Defects and traps found (all logged in GO_NOGO / PROTOCOL; none changes default behaviour of an existing input)

1. **My own silent bug**: the first C++ `pair_count` monitor used `orientation.v1` (not a1, which is `orientationT.v1`); stem and kissing counts of the first L2 and L3 runs were wrong (about 1.4 of 10 stem pairs). Found by recounting a checkpoint configuration with numpy (`check_monitors.py`: 32/32 agree after the fix); CV, windows, swaps, energies were unaffected; all monitor-dependent runs were repeated. The Python driver had the same error (never used for production). Lesson recorded in GO_NOGO G9: validate monitors on MD output, not only on seeds.
2. CUDA `meta_com_trap` ignores the minimum image (section 2). Existing code, not changed.
3. `master` does not compile with `-DMPI=ON` (PT_VMMC `strcat` on `std::string`): fixed with lane ENV's patch.
4. The self-consistent WHAM iteration of the first analysis version stopped far from the solution for 16 weakly overlapping windows (5 kT tilt in the tails); replaced by the convex dual solved with L-BFGS (the MBAR PMF always agreed with the unbiased histogram). WHAM vs MBAR gate is evaluated for F < 4 kT (bin-centre bias of WHAM in sparse tails).
5. An instantaneous change of r0 by 1.5 su at k = 10 (150 kT/su on a terminal nucleotide) destroys the ssDNA 15-mer; window spacing times k must stay at a few kT/su, and seeds that start far from their window need a ramp (`umbrex_ramp_blocks`; without it the 2KOC folded seeds pulled to c = 3-10 crashed 2 of 10 windows).
6. `john` thermostat: a harmonic window's variance has a +-5 % statistical error even after 4e6 steps (long amplitude correlation); no thermostat bias is established (PROTOCOL A2). The pass band of the variance test (0.0085-0.0115) uses a block-bootstrap error.
7. Per-pair swap identity <exp(-Delta)> is not usable as a detector (PROTOCOL A3).
8. The ENV oxpy installs are builds of master: the MutualTrap binding needs a build of this branch (done in `install/cpu`, `install/cuda`).
9. MPS needs the pipe directory on a node-local disk and `mpirun -x` for the variables (section 4). phx GPU nodes are shared with other users' jobs (other users' LAMMPS processes were present on the V100 node's other GPUs; only the allotted GPU was used).

## 7. Compute used (caps: 600 core-h, 60 GPU-h for the lane)

CPU: about 300 core-h of actual work (L1a 8, L0b about 8, L2 first and second runs about 110, L2b about 84, L3 about 50, tests and relaxations rest), spread over placeholder allocations on phx compute nodes (several of them idle at times; all my placeholders were cancelled or expired, `squeue -u <user>` shows only other sessions' jobs and, until the last runs finished, `umbrex_hold3`). GPU: about 1.5 GPU-h of benchmarks (V100) inside 8 GPU-h of allocations. No ringtail, goldfinch or pronghorn use beyond the first non-oxpy smoke runs (ringtail, nice, <= 2 cores). Local PC: pure-Python tests only.

## 8. Reproduction and resume

* Branch and commits (author SubhajitRoyPartho, no attribution, not pushed): see section 9. Protocol md5 of each run is in `<rung>/run/PROTOCOL.md5` together with the commit hash at launch.
* Tests: `pytest -q examples/OXPY_UMBREX/test_umbrex_core.py`; `make test_umbrex` (or `install/mpi/bin/umbrex_selftest`); oxpy: `test/OXPY_UMBREX` (needs the branch's oxpy).
* Build on phx (compute node only): `<WORK>/umbrex/scripts/build_umbrex_mpi.sh mpi|mpicuda` (run through `srun --jobid=<placeholder> --overlap`; sources synced with `git ls-files -co | tar` to `/scratch/$USER/oxdna_enh/umbrex/src/oxDNA`).
* Run a set: `mpirun --oversubscribe -n <windows> /scratch/$USER/oxdna_enh/umbrex/install/mpi_joint/bin/oxDNA_umbrex input_<set>` in the run directory (`runs/l2/run`, `l2b/run`, `l3_1l2x/run`, `l3_2koc/run`, `l1a/prod`); the same command resumes from the newest common checkpoint.
* Analysis: `analyze_rung.py out_A1:A1 ... --state "kiss>=4,stem>=8" --box-L 80 --bins ...`, `analyze_umbrex.py out_A1:docked out_B1:undocked ... --rt-low .. --rt-high ..`, `l1a_compare.py`, `eval_l0b.py` (examples in `<WORK>/umbrex/scripts/` and the `*_gates.json`/`*_rung.json` files next to each data directory).

## 9. Commits on `enh/umbrella-exchange` (author SubhajitRoyPartho, not pushed)
e93d3b45 protocol, go/no-go, Python core, binding, analysis, tests (before production) | e52be441 P1 gates, C++ tool, selftest, docs, MPI compile fix | 4d4dc15a C++ gates C2/C3, L1a pilot and go, timing, B5/pool helpers | 9fb2f807 L2 setup, go, A4/A5 | 1192b7db L3 systems, ramp, WHAM dual solver, L1a result | 888e30db monitor fix, check_monitors, rung analysis, A7 | e8804883 joint restraint (umbrex_pairs), L2b, A8 | 2878a326 performance notes | 27418651 unimolecular analysis (HEAD; plus the last commit of this report if listed by `git log`).

## 10. Open items / what to do next
1. The kissing complex and the pseudoknot need a second window coordinate (stem count) or temperature x window exchange; `oxDNA_umbrex` has the machinery for several restrained distances (`umbrex_pairs`) but not yet for a stem-count restraint (a force class for coordination exists only for 1-D `meta_*` and MD).
2. E7 (committor) for r and for the joint kissing coordinate.
3. Optional P3 work: copy only the restrained particles from the GPU, one MPI group per GPU; more windows than ranks.
4. Upstream candidates: CUDA `LTCOMTrap` minimum image, `-DMPI=ON` compile fix, the `MutualTrap` oxpy binding, `umbrex` docs page.
