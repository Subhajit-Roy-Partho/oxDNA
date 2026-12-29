# FFS lane protocol (lane FFS of oxDNA-ENH, branch enh/ffs-rna), written 2026-12-28 before any production data

Tags: MEASURED = run in this lane; REPORTED = from a README/paper; HYPOTHESIS = untested. Rates are per MD step unless said.

## S0. What the existing FFS machinery assumes (read from source)
* Engine: `sim_type = FFS_MD`, CPU only (`FFS_MD_CPUBackend`); it stops at the first step at which one of the OR-ed conditions of the
  `ffs_file` holds (checked after every step, never before the first). Order parameters: `bond` (number of listed pairs whose hydrogen-bond
  energy is < `cutoff`, default -0.1; only pairs with energy <= 0 are offered) and `mindistance` (min over listed pairs of the
  base-base distance, or the COM-COM distance with `use_COM = true`).
* Method assumptions (docs/source/ffs.md): single barrier, no metastable intermediate, stochastic dynamics (here: john/brownian thermostat),
  interfaces ordered along one scalar coordinate, A and the interfaces defined by conditions on the same order parameters.
* Force loop re-implemented in the backend (HB, excluded volume, cross stacking, coaxial stacking, Debye-Hueckel for DNA2/DNA3/RNA2); any other
  interaction used to run silently with missing terms (RECON S9). This branch makes it throw (`FFS_MD_CPUBackend::get_settings`).
* `examples/OXPY_FFS` needs oxpy (not built yet, lane ENV); the python drivers of `examples/FFS_example` are older. This lane adds an engine-agnostic
  driver `utils/ffs/` that calls the oxDNA binary (no oxpy needed): `ffs_core.py` (flux, stages, estimators, committor), `oxdna_engine.py`,
  `toy_chain.py` (exact lattice toy), `run_ffs.py` (TOML driver), `test_ffs.py`.
* Direct FFS as implemented (Allen, Frenkel, ten Wolde 2006): flux = first crossings of L0 after the last visit to A divided by the A-labelled
  simulated time (continuing trajectory; a visit to B rewinds the walker to the A configuration that started the cycle); stage probabilities from
  trials started at uniformly chosen stored crossing configurations of L_i (new seed, refreshed velocities), success = L_{i+1} before A;
  rate = flux * prod P. The scheme of examples/OXPY_FFS (flux by independent restarts from one configuration) is available as `flux.mode = "restart"`.

## S1. Controls (rule: a method must reproduce a known answer, and a wrong rule must be detected, before any RNA run)
1. Toy with exact solution (tests in `utils/ffs/test_ffs.py`, run on every change): flux, every stage probability and the rate agree with exact
   linear-algebra values within 4 standard errors (3 replicas); the exact FFS rate equals the quasi-stationary decay rate to 2e-3; negative controls
   that must fail: back leg ending at "below L0" (counts re-crossings) inflates the flux >30 %; an unreachable interface gives zero crossings and the bound
   3/T; a start outside A is refused; committor homogeneity test flags a slow hidden variable and accepts a fast one.
2. DNA reference `examples/OXPY_FFS` (DNA2, 72 nt, pair 20/71, interfaces d <= 8,5,3,2 or nb >= 1; A = d > 8). REPORTED: flux 1.478e-6 +- 0.023e-6,
   P = 0.01942+-0.00062, 0.1687+-0.0026, 0.3074+-0.0033, 0.001535+-0.000088, rate 2.285e-12 +- 0.159e-12.
   * S1a: same method (restart flux) and the same interfaces. 4 replicas x 6 walkers, 20 crossings per walker (480 crossings), trials per replica
     [2500, 1500, 1500, 8000]. Pre-registered pass rule: for each of flux, P1..P4 and the product, z = (x - ref)/sqrt(se_x^2 + se_ref^2), |z| <= 2.5;
     otherwise "not reproduced" and the numbers are reported.
   * S1b: same interfaces with the standard continuing flux (4 x 6 walkers, 300 cycles per walker, warm-up 2e6 steps), trials per replica [2000, 1500, 1500, 4000].
   * S1c: as S1b with A moved outward to d > 11 (rule: A boundary = L0 boundary + 3 simulation length units, so that a crossing of L0 is an excursion),
     same trial numbers.
   * Question asked of S1b/S1c (HYPOTHESIS, pilot indication: first arrival from the start configuration takes ~8e5 steps, re-entries after a return to A take ~1e3 steps):
     with A adjacent to L0 the restart flux and the continuing flux are different quantities; the product flux*prod(P) is invariant only if flux and P use the same
     definition of A. Decision rule: rate_S1b and rate_S1c are called consistent if their ratio is within 2 combined standard errors (log scale).
   * Negative controls on oxDNA: (i) an unreachable L0 (`d1 < 0`) gives 0 crossings and a flux bound; (ii) a flux start in the bound basin (SHOOT_04 success configuration)
     is refused ("not in A"); (iii) an unsupported interaction (LJ) aborts (`test_unsupported_interaction_fails_loudly`).
3. Time step check for the flux/P product (only if S1b and S1c disagree with S1a): stage-0 probability and continuing flux at dt = 0.001 and 0.002.

## S2. RNA2 regression test and example
* `test/RNA/FFS_MD_RNA2` (RNA2 8-bp duplex, `FFS_MD`, conditions never met): the run level, and the quick level compares the energy average with the MD backend of the same system
  (reference value measured with sim_type = MD, same seed and parameters, committed with its provenance).
* Equivalence test (utils/ffs, needs the binary): the FFS_MD energy trace equals the MD trace of the same system and seed (RNA2) to 1e-6 relative over 2000 steps; the
  `bond` order parameter at every printed step equals the number of pairs of `hb_list` below the same cutoff (RNA2 hb_list is the reference criterion), including the
  case of a mismatching partner (negative control: a pair list with a non-complementary pair must give nb = 0 and a warning).
* `examples/FFS_MD_RNA2` : RNA2 variant of the OXPY_FFS layout (interaction_type = RNA2, salt_concentration, stem topology), driven by `run_ffs.py`.

## S3. Application (RNA2). Rules fixed now; system-specific numbers are added as dated addenda BEFORE each production run
* Interface placement (rule): (1) choose the order parameter from the structure: stem bond count `nb` (pairs from the folded structure, checked against hb_list) as the progress variable,
  and for association a distance coordinate; A and B from structure (B = all stem pairs formed or the PDB-derived count threshold given per system, A = no stem pair and, for association,
  centre distance above the first interface); (2) pilot: 1 replica, continuing flux, a pool of >= 100 crossing configurations at L0, trials from L0 recorded with the order-parameter trace
  (print every 100 steps); the empirical probability of reaching each order-parameter level before A gives P(level | L0); (3) interfaces are the levels where the cumulative probability falls by a factor
  of ~3-8 per step (target stage probability 0.1-0.35, the optimum range of Allen et al. 2006), at least one stage with nb jump of 1; (4) the interface set, trial numbers and time limits are written
  in `PROTOCOL_ffs_addendum_<system>.md` and committed; production uses new seeds and new replicas, never the pilot data.
* Gates (from the programme plan): E7 committor adequacy (>= 50 shots, >= 30 configurations, p-value of homogeneity >= 0.01, else report "coordinate not sufficient"); E8 interface probabilities with
  bootstrap-over-configuration errors and independent replica flux estimates (>= 4 replicas), cost per crossing recorded; E9 control passed.
* Cross-check of rates: for a two-state hairpin the ratio of the closing and opening rates (both by FFS) must equal K = p_folded / p_unfolded from the equilibrium (VMMC or unbiased MD histograms with the same state definitions)
  within 2 combined standard errors; for a bimolecular duplex the ratio k_on/k_off equals K_box = (V_box / V0 ) K_std with V0 = 1/(N_A * 1 M) in simulation units
  (V_box = box volume of the run, one pair per box), standard state 1 M = 0.602 nm^-3 = 0.602 * 0.8518^3 su^-3 = 0.372 su^-3.
* Budget: lane total <= 600 core-hours on ringtail (<= 24 threads, nice) plus phx jobs only inside the programme cap; no goldfinch/pronghorn.
