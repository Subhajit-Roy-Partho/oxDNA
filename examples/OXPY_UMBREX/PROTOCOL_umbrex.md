# PROTOCOL_umbrex: restrained umbrella sampling with window exchange (lane UMBREX, oxDNA-ENH programme)

Written 2026-12-28, committed on branch `enh/umbrella-exchange` BEFORE any production data of the application ladder
(rungs L1 and up). Pure-python toy runs, unit tests and the `kis_smoke` engine timing run (CPU master binary, 3e5 steps, 1KIS
docked start, only used to measure speed and to see that the restraint is honoured) exist already; they are listed in section 9.
Tags: MEASURED, REPORTED, HYPOTHESIS as in COMMON.md. Every threshold below is HYPOTHESIS (no literature value) and is fixed now; a
change after production data exist needs a new dated entry in section 10 (amendments), never a silent edit.

Inputs: COMMON.md, PLAN.md section 4 (gates E1-E9), RECON 1.4, 1.6-1.8, 1.10, 2.3, 5(a), R1 umbrella review (sections 3, 7), R2 trap review
(true pair list), LIT-A. Code: `umbrex_core.py` (exchange rule, driver, restart), `umbrella_rex.py` (oxpy driver), `umbrex_analysis.py` and
`analyze_umbrex.py` (WHAM, MBAR, gates), `test_umbrex_core.py`.

## 1. Method (fixed)

* One replica (rank) per window, same unbiased Hamiltonian, harmonic restraint `U_w(s) = k_w (s - c_w)^2 / 2` on the distance `s` of two particles,
  realised as a **symmetric pair** of two `mutual_trap` entries (never one; `check_symmetric_traps` refuses a one-sided file; RECON 2.3 S1:
  VMMC var 0.329 vs 0.0108, MD crash). `r0` and `stiff` are changed between blocks through the new oxpy `MutualTrap` binding
  (`rate = stiff_rate = 0`), on CPU and CUDA (CUDA re-copies the trap parameters at every `run()`, `MD_CUDABackend.cu:314,708`).
* Block = `block_steps` MD steps. After each block all ranks all-gather the CV (one float), then decide the same swaps from a shared stateless stream
  `rng(seed, block)`: adjacent window pairs (w, w+1), alternating parity (block even: pairs starting at an even window, odd: odd), accept with
  `min(1, exp(-Delta))`, `Delta = beta [U_a(s_j) + U_b(s_i) - U_a(s_i) - U_b(s_j)]` (replica i in window a, replica j in window b). Parameters are exchanged,
  configurations and velocities stay with the rank (no rescaling needed: same temperature). For a harmonic restraint the exchange needs no extra
  energy evaluation (the unbiased energy cancels).
* Equilibration stage: the first `equil_blocks` blocks run without exchange (windows relax toward their centres); these blocks are logged with
  `phase = 0` and are not production. Burn-in of production is determined afterwards by Chodera detection (E2), never by a fixed fraction.
* Outputs per run: `series_rank*.dat` (block, window, phase, CV, monitors, energy), `assign.dat`, `swaps.dat` (every attempted pair with Delta and
  p), `stats.json`, checkpoints every `ckpt_every` blocks (conf + assignment + statistics; restart re-uses the newest block that all ranks have;
  series are truncated to it). Restart changes the MD seeds (the new sequence differs from the old one on purpose).
* Estimators: MBAR (own dual-L-BFGS solver on the sample level) and WHAM (histogram form, bias at bin centres), both on series thinned by the statistical
  inefficiency; bootstrap by resampling blocks within each window; reweighted state populations by MBAR weights from structure-defined monitors.
* Standard state (reported explicitly, every free energy of association): `dG_box = -ln(P_bound / (P_unbound + tail))` for one pair in a cubic periodic box
  of side L (tail = free density at the largest sampled r times the box volume outside the sphere of radius r_max, requires r_max <= L/2),
  and `dG_std = dG_box - ln(V_box / V0)` with `V0 = 2.687 su^3` (1 M, 1 su = 0.8518 nm); the correction `-ln(V_box/V0)` is printed separately.
  1 su = 0.8518 nm, kT = T / 3000 (T in K) in simulation energy units.

## 2. Window design rule (fixed; the R1 acceptance law)

Flat-profile swap acceptance depends on `z = spacing * sqrt(beta k)`: z = 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 gives 0.72, 0.48, 0.29, 0.157, 0.077, 0.034 (R1, REPORTED
from a flat-profile Monte Carlo; checked by the lead at z = 2.68: 0.058 vs 0.066). Design target: **z <= 1.5**. Window variance without chain contribution is
`kT/k`; windows must overlap: neighbour overlap-matrix element >= 0.03 (E5). Window centres must also be reachable: stiffness large enough for the mean CV to follow
the centre (`|<s> - c| <= 0.5 su` inside the target range, R1 gate GB), which is checked from the pilot.
One recorded adaptation after the pilot (from R1 U1a), nothing else may change: median acceptance < 0.20 or any pair < 0.05: halve the spacing in the offending region
and restart from the pilot's final configurations; median > 0.60: double the spacing. Production budgets are set before the pilot and are not extended afterwards.

## 3. Pre-registered gates (PLAN section 4, applied per run set unless marked)

E1 two-sided: every window from >= 2 starts per side (A: compact/docked, B: extended/undocked), seeds recorded; per-window CV mean within 2 SEM and KS <= 0.2 in >= 90 % of windows.
E2 Chodera burn-in (restricted to [0, N/2]), drift between halves of the remainder <= 1 SEM (implemented as |z| <= 2 for a difference of two half-means, the SEM of a difference being sqrt(2) larger).
E3 ESS >= 50 per window, run >= 20 tau_int. E4 bootstrap 95 % interval of each delta-G <= 2 kT. E5 |dF| <= 2 kT between halves, WHAM vs MBAR <= 0.5 kT, neighbour overlap >= 0.03.
E6 threshold robustness: delta-G with state definitions shifted (-1, 0, +1 level, see rungs) within 2 kT; states from the structure, never from the native-start spread.
E7 committor flatness / BIC screening: NOT part of this lane's production (needs shooting runs); each RNA result is therefore stated "at the restraint coordinate r, committor not tested".
E8 swap acceptance median >= 0.2 and no pair < 0.05 after burn-in; coordinate-space round trips of the replicas (replica CV goes between the two structure-defined end states) >= 2 per replica (median).
E9 controls: the method reproduces a known answer on its toy/B5/DNA rung and a deliberately wrong rule is detected.
Additional run-level diagnostic (INFORMATIONAL, from the swap log, no gate; see A3): the swap identity `<exp(-Delta)> = 1` per pair.
A run that fails a gate is reported inconclusive with the numbers.

## 4. Application ladder (each rung gated by the previous)

**L0 toy (pure python; DONE, tests committed).** 1-D F(s) = 3 (s^2 - 1)^2 kT, 9 windows c = -2..2, k = 8 kT (z = 1.41), 3000 blocks x 20 Metropolis steps,
exchange vs independent windows vs analytic. Pre-set pass thresholds (set after exploratory runs on seeds 3 and 4, see section 9): per-window mean chi2 (sum z^2 over 9) < 35; MBAR and WHAM PMF within
0.35 kT of the analytic PMF where F < 4 kT; MBAR vs WHAM < 0.5 kT; f_k within 0.15 kT; neighbour overlap > 0.03; swap acceptance median > 0.2 and min > 0.05; >= 2 round trips; pooled swap identity within 0.15 of 1.
Negative control (sign-flipped rule `exp(+Delta)`): chi2 > 100 and max |z| > 6; detailed balance of the swap kernel counted on exact joint-state draws (2 replicas, 2 windows,
200,000 draws): max |z| of (N(x,y) - N(y,x))/sqrt(N(x,y)+N(y,x)) < 4 for the correct rule and > 8 for the wrong rule. Restart bit-exact; resume refuses changed windows.

**L0b engine toy (oxpy, CPU MD; after ENV).** Two non-interacting LJ particles (box 40 su, only d >= 3.6 su is populated) with a user `potential_grid` on a
`meta_com_trap` (double well in d, barrier 6 kT, plus walls; `toy/make_toy.py`), restrained windows in d with the symmetric trap pair moved through the binding. Analytic: p(d) ~ d^2 exp(-beta[V_lin(d) + U_w(d)]) (V_lin = the linear
interpolation of the grid, exactly what the force uses). 12 windows c = 3.8 .. 8.2 (spacing 0.4), k = 12 kT/su^2 (z = 1.39), `block_steps` fixed by the pilot (tau_int of d <= 10 blocks), 4,000 production blocks.
Pass: sum z^2 < nw + 6 sqrt(2 nw) (= 41 for 12 windows), MBAR PMF within 0.35 kT of analytic where F < 4 kT, E3, E5, E8. Negative control (engine run with the wrong rule): chi2 > 2 x the pass threshold and max |z| > 6, else the toy is declared insensitive (the barrier is raised, nothing else) and the control repeated.
The barrier of 6 kT was chosen from pure-python surrogate runs of the same effective profile F(d) = V(d) - 2 ln d with the pure-python engine (3000 blocks; barrier 2.5 kT: wrong rule indistinguishable, chi2 19 vs 11; 5 kT: 73 vs 5; **6 kT: 120 vs 7.6, min pair acceptance 0.11**; 8 kT: 932 vs 15, min acceptance 0.06; 15 kT: pair acceptance 0.00, z law violated). No engine data were used.
Also: variance of a single fixed window at k = 10 (kT = 0.1, T = 300 K) of the distance of a ssDNA 15-mer (RECON B5, `test/DNA/SSDNA15`, particles 0 and 14): var(d) in [0.0085, 0.0115] (kT/k = 0.010; MEASURED two-entry MD 0.0096).
Binding test: change `r0` of a running replica from Python between two `run()` calls and require `<d>` of the next block to follow it (|<d> - r0| < 0.1 su at k = 10).

**L1a B5 ssDNA 15-mer end-to-end distance (MD, CPU/GPU).** `test/DNA/SSDNA15`, particles 0 and 14, PBC = 0, 300 K, `john` thermostat (dt = 0.003, newtonian_steps 103, diff_coeff 2.5, as RECON's trap test).
Windows c = 3.0 .. 9.0 step 0.4 (16 windows), k = 1.0 (beta k = 10, z = 1.26). Two seed types per window (A: compact configurations from the unrestrained chain with d nearest the centre, B: extended ones; one pool of unrestrained frames).
Controls: (i) independent windows (rule `never`) with the same windows and seeds, MBAR; (ii) unbiased MD of the same chain, 2 runs of 1e8 steps, histogram of d; E9 pass: exchange PMF vs independent MBAR vs unbiased histogram within 0.5 kT in bins where the unbiased histogram has >= 200 effective counts and F < 4 kT above its minimum; no free-energy difference beyond 0.5 kT between the two seed types; gates E1-E5, E8.

**L1b DNA 6-bp duplex DS6 vs native VMMC umbrella and NN.** `examples/METADYNAMICS/DS6/base` (strands GCAATG/CATTGC, 6 base pairs 0-11, 1-10, 2-9, 3-8, 4-7, 5-6), DNA2, salt 1.0 M, T = 323.15 K (50 C, as the example), cubic box 20 su (the example's 15 su box is too small for a closed-form tail, r_max <= L/2 is required; the standard-state free energy is compared, not the box value).
Restrained CV: d(particle 2, particle 9) (a central base pair). Windows c = 1.0 .. 8.0 step 0.5 (15 windows), k = 8 kT/su^2 (z = 1.41), to be adapted once by the pilot rule. Monitors: `hb_count` = number of the six native pairs with base-site distance < 0.6 su and a1.a1 < -0.5
(validated on the initial duplex configuration: must count 6; and 0 for the unbound state), and the base-pair distances. States: bound = hb_count >= 4; E6 variants hb_count >= 3, 4, 5.
Observable compared: dG_std (association at 1 M standard state; dG_box for one pair in the 20 su box, V_box = 8000 su^3, is reported as well) and the bound fraction. References: (a) native VMMC umbrella result of lane VMMCUMB on the identical system if
its report exists with matching interaction, salt and T (box may differ: compare dG_std; tolerance: |dG_std(UMBREX) - dG_std(VMMC)| <= 1.5 kT incl. both 95 % intervals, HYPOTHESIS); (b) nearest-neighbour (SantaLucia 1998 unified parameters, salt 1 M, dG degrees at 323.15 K for association at the 1 M standard state; the box concentration of the 20 su box is 3.4e-4 M and only enters the dG_box printout) dG at 323.15 K, compared with
a stated tolerance of 2 kcal/mol (HYPOTHESIS: oxDNA is not fitted to this duplex; this is a plausibility check, not a gate). If (a) is not available, L1b is reported against (b) only and marked "no native cross-check".
Seeds: A bound (initial duplex), B unbound (strands pulled to windows' distance by 300 blocks without exchange from the frame pool of a high-temperature run); two replicate seeds each.

**L2 RNA2 kissing complex 1KIS (stock oxRNA2 MD, GPU/CPU).** Topology `sim.top` (32 nt, strands 0-15 and 16-31, old-style), stock RNA2 (`interaction_type = RNA2`, `salt_concentration = 0.125`, `use_average_seq = false`, repo `rna_sequence_dependent_parameters.txt`),
T = 310.15 K, box 80 su (the box of the previous runs), thermostat `john`, dt = 0.005 (stable on the 3e5-step smoke run, MEASURED energy not blown up; a `thermostat = no` energy-conservation check with the trap on is part of GO_NOGO).
True pairs from the PDB (R2, `data/pdb/1KIS.pdb`, >= 2 H-bonds <= 3.5 A): stem A (0-15, 1-14, 2-13, 3-12, 4-11), stem B (16-31, 17-30, 18-29, 19-28, 20-27), kissing (5-26, 6-25, 7-24, 8-23, 9-22, 10-21); 16 pairs. The old fixed-reference annotator (33 pairs, 12 non-complementary) is not used.
Restraint CV: r = distance between particles 7 and 24 (middle kissing pair, COM distance, PBC); docked value 1.16-1.27 su, median 1.21 (MEASURED from the 11 docked final configurations of native-start sets, R2 data), so r_dock = 1.2.
Windows (R1 U1): c_j = 1.2 + j, j = 0..15 (16 windows, spacing 1.0), k = 1.5 kT/su^2 = 0.1551 (z = 1.22, flat-profile acceptance ~0.38). Monitors: kiss = pair_count over the 6 kissing pairs, stem = pair_count over the 10 stem pairs (criterion base-site distance < 0.6 su and a1.a1 < -0.5, base site = pos + 0.4 a1; the criterion is accepted only if it counts 16/16 on the native fixture and 0 kissing pairs on the separated hairpins, GO_NOGO),
kiss_mean = mean distance of the 6 kissing pairs, energy. States (structure-defined): docked = kiss >= 4 and stem >= 8; E6 variants (kiss, stem) = (3, 7), (4, 8), (5, 9).
Seeds from BOTH sides from the common frame pool of the 88 final configurations in `<REVIEWS>/R2_trap/data/umb/1KIS_stock_*` (docked-side pool A = final configurations of the native-start sets `native1`, `native2`; undocked-side pool B = final configurations of `unfolded1`, `unfolded2`;
each window takes the pool member whose r is nearest its centre, ties to the lower replica index, files copied unchanged). Replicates: A1, A2, B1, B2 (distinct MD seeds; A2 and B2 take the second-nearest pool member where available). 4 sets x 16 windows = 64 replicas. Equilibration without exchange: 200 blocks; a window whose mean r over the last 100 equilibration blocks
is more than 1 su from its centre is recorded "not reached" and enters no claim about reaching it.
Run length: pilot 1,000 production blocks per set with the adaptation rule of section 2; production 8,000 blocks per window (`block_steps` 2000 = 10 time units, set by the pilot only through tau_int(r) <= 10 blocks), first part discarded by E2; budget 64 x (200 + 1000 + 8000) x 2000 steps = 1.2e9 steps ~ 33 CPU-core-hours at the measured 1e4 steps/s per core (MEASURED 3e5 steps in 30 s on a loaded ringtail core), i.e. also cheap on GPU.
Report: PMF F(r) (kT), standard-state binding free energy for each set and the pooled estimate, population of docked and undocked states, E1-E8. Claims allowed: "docked state is / is not the equilibrium state of stock oxRNA2 at 310 K, 0.125 M, in this box at the stated standard state" with the interval and with "committor not tested" (E7). If A and B disagree beyond E1: the result is "r is not a sufficient coordinate or sampling is not converged" (inconclusive), not a free energy.

**L3 further RNA structures (development pool, PDB panel `data/pdb_panel.json`, not curated blind; held-out and sealed splits are not touched).** At least two of: 2KOC (UUCG tetraloop hairpin), 1ZIH (GCAA tetraloop hairpin), 1L2X (pseudoknot, restrain the closing pair of stem S2, monitors S1, S2 counts from the PDB true-pair list of the R2 procedure).
Same machinery and gates as L2. Restraint CV for a hairpin: distance of the two terminal nucleotides of the stem (closing base pair partners of the first and last stem pair), windows c = r_native .. r_native + 12, k = 1.5 kT/su^2, spacing 1.0 (z = 1.22 at kT-scaled k), monitors: stem pair_count over the PDB true stem pairs. The exact residue indices, native distances, state thresholds and box are fixed by a dated amendment (section 10) before the first production block of that structure, from the PDB file and the structure-preparation check in GO_NOGO; all numbers of the gates stay as above.
Conversion of PDB to oxRNA2 topology/configuration and relaxation is part of the preparation (documented, with the stem counts of the relaxed fixture checked against the PDB pairs).

## 5. Compute rules and budget (HYPOTHESIS allocation inside the programme caps of 300 GPU-h and 5,000 core-h)
* Local PC: tests of pure-python code only (<= 4 cores, nice). Engine runs: ringtail CPU (<= 24 cores, nice, shared host load ~38 on 2026-12-28) or phx via sbatch (private queue, account <= ~90 jobs, compute nodes only, MPS for several GPU processes per GPU, placeholders scancelled when done). No goldfinch/pronghorn.
* Lane budget: <= 600 CPU core-h and <= 60 GPU-h. CPU and GPU cost per window are measured and reported (speed of the 32-nt 1KIS system: CPU 1e4 steps/s per core MEASURED; GPU to be measured on phx).
* ENV (`<WORK>/env/READY`) is required for all oxpy runs. Until then only the CPU master binary on ringtail is used, for non-oxpy engine smoke (speed, dt stability).

## 6. Honesty rules
* Production runs are launched only after the corresponding GO_NOGO items are ticked and the protocol commit hash is recorded in the run directory (`PROTOCOL.md5`).
* Numbers in the report are recomputed from the raw `series_rank*.dat`, `swaps.dat` and `stats.json`; delegated (opencode) work is not used for any reported number.
* Failures and nulls are reported plainly. A pilot is used only for window design; its data are not pooled into production results unless stated.

## 7. Known limits, stated now
* Distance windows restrain one pair of COM positions; docking also depends on loop orientation and register (R2 HYPOTHESIS); r may be an insufficient coordinate: E1 (two sides) and the unresolved E7 are the guards.
* The MD thermostat (`john`) is Andersen-like: kinetics of the restrained replicas are not physical; only equilibrium quantities are claimed.
* oxRNA3 (MC2 patched engine) is out of scope (no MD, no oxpy); this lane is stock oxRNA2/oxDNA2 MD.
* The monitors (pair counts) are geometric proxies, validated on structures (GO_NOGO), not the engine's HB energy.

## 8. Standard-state and units record
V0 = 1660.54 A^3 = 2.687 su^3; box 80 su: V_box = 5.12e5 su^3, -ln(V_box/V0) = -12.16 kT (MEASURED by the unit test arithmetic, `binding_free_energy`); box 20 su (L1b): V_box = 8000 su^3, correction -8.00 kT.

## 9. What exists before this commit (declared, so that nothing is pre-registered after the fact)
* Pure-python toy: exploratory runs with seeds 3 and 4 (the pass thresholds of L0 were chosen from them), then the committed tests (seed 3 and seeds 11, 21, 22 for restart/analysis checks).
* Engine smoke on ringtail (CPU master, non-oxpy): 1KIS docked start, trap pair (7, 24) k = 0.155, r0 = 4.2: r stayed at 1.19-1.23 for 3e5 steps (the docked state resists a 4.5 kT/su pull), speed 1e4 steps/s. No distribution was analysed.
* No MD production data of any rung L1-L3.

## 10. Amendments (dated)
**A1 2026-12-28 (owner instruction, COMMON.md section 8): production driver in C++.** The Python/oxpy driver of this protocol is the reference oracle; production data come from the C++ program `oxDNA_umbrex`
(MPI, one rank per window, CPU or CUDA MD, same exchange rule, same file formats, restraint centre/stiffness changed through the C++ `MutualTrap` objects; no oxpy at run time; input keys `umbrex_*`, see docs/source/umbrex.md).
Differences that do not change the statistics: the exchange uses a splitmix64 stream seeded by (seed, block) instead of numpy's; the C++ MD seed after a restart differs. P1 gates G1-G8 were passed with the Python driver; C1-C5 of GO_NOGO are the P2 acceptance of the C++ tool.
**A2 2026-12-28 (engine observation, no protocol change):** variance of a restrained window under the `john` thermostat carries a +-5 % statistical error even for 4e6 steps (amplitude correlation time of the harmonic oscillator; a pure-harmonic pair window gave var/analytic 0.92, 1.06 at dt 0.005 and 0.002, Langevin 1.003-1.009 with 1-6 % block errors); no thermostat bias is established. Variance tests therefore use a block-bootstrap error, and the pass band of G5 stays [0.0085, 0.0115]. Window jumps: an instantaneous change of r0 by 1.5 su at k = 10 (force 15, 150 kT/su) destroyed the ssDNA 15-mer (bond length error); the exchange changes r0 by one spacing (<= 1 su) at k <= 1.5 kT/su^2 and by <= 0.4 su at k = 1 for the ssDNA windows, forces of a few kT/su.
**A3 2026-12-28 (MEASURED, supersedes the per-pair swap-identity criterion of G2/L0):** the per-pair swap identity is too noisy to be a detector: over 6 further seeds of the Python toy the minimum over pairs was 0.67-0.97 for the correct rule (2 of 6 below 0.7) and 0.40-0.64 for the sign-flipped rule; the C++ toy gave 0.70 and 0.78. It stays in `stats.json` and the analysis as information. The negative controls rest on the per-window distributions (chi2), the detailed-balance counts and the PMF.
**A4 2026-12-28 (before L1a production):** (i) a ssDNA 15-mer has no two metastable sides, so the E1 check of L1a is a replicate check from two independent unbiased pools A and B (windows start from the frame of the pool nearest their centre; no seed from the extremes, whose force on the end nucleotide, 80 kT/su, is not survivable); (ii) the unbiased reference is two runs of 1e8 steps (finished), d range 0.46-8.93 su, mean 4.62 (run 1: 4.633, run 2: 4.609), so the windows 3.0-9.0 of the protocol cover only the upper part of the distribution and the comparison with the unbiased histogram is restricted to bins within [3, 8] with >= 200 effective counts; (iii) `energy_file` is mandatory in the input of oxDNA_umbrex and `trajectory_file` must not be /dev/null (output_prefix is prepended to it).
**A5 2026-12-28 (before L2 production):** pilot and production of L2 are one run of 9,200 blocks per set (200 without exchange, then 9,000 with exchange; the protocol's 1,000-block pilot + 8,000-block production without adaptation). At block 1,200 the pilot rule of section 2 is applied to the post-equilibration swap acceptance; if it triggers, the run is stopped, the windows adapted, and the sets restarted from the final configurations of the pilot (the pilot data are then not pooled). Block length 2000 steps (10 time units) is kept unless tau_int(r) > 10 blocks in the pilot. Trajectories are written every 2e5 steps (R2 recommendation 6).
**A6 2026-12-28 (L3 systems fixed before their production data; development-pool structures, no sealed or held-out data):**
* 1L2X (pseudoknot, 27 nt, PDB residues 2-28 = particle 0-26): restraint = distance of the middle S2 pair, particles 9 and 25 (COM, PBC), windows 1.2 + j, j = 0..9 (10 windows, spacing 1.0), k = 1.5 kT/su^2 = 0.1551; monitors s1 = native pairs 1-16, 2-15, 3-14, 4-13, 5-12 and s2 = 8-26, 9-25, 10-24 (PDB true pairs, R2 procedure `pdb_pairs.py`, >= 2 H-bonds <= 3.5 A), same pair_count criterion; folded = s1 >= 4 and s2 >= 2, E6 variants (3,1), (4,2), (5,3). Topology and sequence: R2 `d1/1L2X_stock_n00/sim.top`; seed pools = final configurations of the R2 `1L2X_v11_native*` (A) and `1L2X_v11_unfolded*` (B) sets (coordinates of an oxRNA3-v1.1 MC2 run used only as starting points of stock oxRNA2 MD).
* 2KOC (UUCG hairpin, 14 nt, GGCACUUCGGUGCC): PDB model 1 converted with `oat PDB_oxDNA` (new-style topology, 5'->3', particle index = residue order), box set to 40 su, relaxed with the `min` backend (20,000 steps) and 4e5 MD steps (dt 0.002, `max_backbone_force` 5) at 310.15 K, stem count 5/5 afterwards (fixture in `<WORK>/umbrex/l3_2koc/fixture`); restraint = terminal pair, particles 0 and 13, windows 1.2 + j, j = 0..9, k = 1.5 kT/su^2; monitor stem = PDB pairs 0-13, 1-12, 2-11, 3-10, 4-9; folded = stem >= 4, E6 variants 3, 4, 5. Pools: frames (every 5th of 300) of an unbiased 3e6-step MD of the fixture at 310.15 K (A, all folded, r 1.14-1.35) and at 400 K (B, melted, r 1.15-7.7), `split_traj.py`.
* New option `umbrex_ramp_blocks` (C++ tool): during the first 100 equilibration blocks the restraint centre moves linearly from the distance of the seed to the window centre. Needed because a smoke run of 2KOC set A1 without ramp crashed (bonded neighbours exceeded range in 2 of 10 windows: all A seeds are folded at r = 1.35 and window 9 pulls with 1.4 energy units); with the ramp the smoke run passed. L2 runs, which were started before, do not use it.
* The pilot rule of section 2 is applied post hoc on the first 1,200 blocks of set A1 of each system; the runs are not stopped for it (each set takes ~15-30 min).
**A7 2026-12-29 (bug found and fixed before any reported L2/L3 result; the data of the first runs are not used for states):** the pair_count monitor of the first C++ version read the a1 vector from `orientation.v1`; the engine's a1 is `orientationT.v1`. The monitor columns (kiss, stem, s1, s2) of the first L2 runs (all four sets, 9,200 blocks) and of the interrupted first L3 runs were therefore wrong (about 1.4 stem pairs of 10 instead of 10), while the CV, windows, swaps, energies and checkpoints were not affected. Found by comparing the series row of a block with a numpy recount on the checkpoint configuration of the same block (`check_monitors.py`; 32 of 32 comparisons agree after the fix). The Python driver had the same error in `umbrella_rex.py` (fixed, never used for production). All L2 sets were rerun with the fixed binary (same seeds; the first runs are kept in `run1_monitor_bug/` and give a determinism check of the CV series), the L3 sets were started after the fix. G9 of GO_NOGO is amended: the monitor must be verified against an independent numpy recount on an MD checkpoint, not only on the seed configurations.
**A8 2026-12-29 (L2b, joint restraint of the six kissing pairs; decided after the CV-only analysis of the first L2 runs, before any L2b data):**
Observation (MEASURED from the series of the four L2 sets, which are not affected by the monitor bug): with the single-pair restraint r = d(7,24) the sets do not exchange across the docking step: the replicas that start docked stay at r = 1.21-1.26 in windows 0-2 (swap acceptance of the pair at the step 0.02-0.07), the replicas that start undocked never dock (set B2: <r> = 2.70, 3.31, 4.00 in windows 0-2, centres 1.2, 2.2, 3.2; round trips in r space 12-23 per replica but all in the undocked branch); E1 fails (KS 0.96 in window 2 between sets A1 and B1), E8 (acceptance, coordinate-space round trips) fails in three of four sets, no free energy is reported from these runs. This confirms the R2 hypothesis that docking is limited by loop orientation/registry rather than by the distance of one pair.
New rung L2b: joint restraint of the six PDB kissing pairs (5-26, 6-25, 7-24, 8-23, 9-22, 10-21), U_w = k_w sum_i (d_i - c_w)^2 / 2, implemented as six symmetric trap pairs with the same centre and stiffness (no new force class; the exchange uses the vector of the six distances). Windows: centres 1.2, 1.7, ..., 4.2 (7 windows, 1.0 kT/su^2 per pair = 6 kT/su^2 on the mean) and 5.2, 6.2, ..., 13.2 (9 windows, 0.25 kT/su^2 per pair = 1.5 kT/su^2 on the mean): z = 0.5 sqrt(6) = 1.22 and 1.0 sqrt(1.5) = 1.22, 16 windows. Collective variable of the analysis: mean of the six distances s (logged with the individual distances d0..d5; u_kn is computed from the six distances). Everything else as L2 (310.15 K, 0.125 M, box 80, john thermostat dt 0.005, 2,000-step blocks, 200 equilibration blocks with a 100-block ramp of the restraint centre from the seed value, 9,200 blocks, sets A1 A2 B1 B2 from the common pool, nearest/second nearest member by the MEAN of the six distances), states kiss >= 4 and stem >= 8 (variants (3,7), (5,9)), standard state by `binding_from_states` with r_max = 13.2 (<= L/2) and the free density taken from the shell [10.2, 13.2], which assumes that at these separations all six distances are approximately the same and equal to the centre-centre separation; the check is the tail flatness reported with every result. Pilot rule: applied post hoc on set A1 at block 1,200; the run is not stopped. Gates as in section 3; E7 not tested.
