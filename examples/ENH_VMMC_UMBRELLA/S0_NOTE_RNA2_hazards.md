# S0 note: native VMMC umbrella, what it does and what must be avoided for RNA2 (lane VMMCUMB, 2026-12-28)

Source read: `src/Backends/VMMC_CPUBackend.cpp` (master f36f1f3a), `src/Utilities/{OrderParameters,Weights,Histogram}.cpp`,
`src/Observables/OrderParameterValues.cpp`, tests `test/DNA/DSDNA8/VMMC*`, examples VMMC_MELTING, RNA_DUPLEX_MELT, HAIRPIN.
Tags: READ = read in code, MEASURED = run here (ringtail, CPU build md5 6af58c3a...).

## 1. What it does (READ unless noted)
* Per trial move: the cluster is built, `pprime` from the energy change, then `pprime *= weight/oldweight`
  (1405-1408). So p_biased(s) = p(s) w(s)/Z. A weight of 0 is a hard wall; `Weights.cpp` rejects negative weights only.
* `bond` OP: counts the listed pairs whose HB energy from the ACTIVE interaction (`_f_hydrogen_bonding`, a function
  pointer taken from the interaction, 106) is < HB_CUTOFF = -0.1 (defs.h:62), so the OP is interaction-correct
  for RNA2, DNA2, DNA3: it does not use the oxDNA2 hb_cutoff of the metadynamics code. A non-complementary pair only
  logs a warning (OrderParameters.cpp:419-426).
* `mindistance` OP: min over the listed pairs of the distance between the base sites (`int_centers[BASE]`, index 2 for
  DNA and RNA nucleotides alike: `RNANucleotide.h:50-54`), binned by `interfaces`. `twist` returns `twist/2*M_PI`
  (should be `/(2*M_PI)`): do not use.
* Output: `last_hist.dat` rows `state(s) count rdata erdata_T...`; `count` raw counts, `rdata` = sum 1/w, `erdata`
  temperature-reweighted sums. energy.dat of the run carries the internal OP state and the weight in the last columns
  (`backend_info` text), which is what this lane uses as the time series.
* The OP is tracked incrementally (add_hb/remove_hb during cluster building); `check_ops()` (from scratch) runs only at
  start-up (205; the call in the move loop is commented out, 838). An independent check is therefore needed: the
  `order_parameters` observable recomputes the OP from scratch at each output.

## 2. Measured here
* M1 internal OP state vs from-scratch `order_parameters` observable, B1 at 72 C, 2e5 steps, 201 samples: 201 agree
  (the gate G2 is repeated on every production run).
* M2 A run started in a state with weight 0 is NOT refused: the first move is accepted (division by `oldweight` = 0) and
  the run leaves the forbidden state (state 7 -> 6 within 1000 steps in the test), silently; the first sample is stored
  with weight 0. Consequence: every window run must start inside its window (the driver/analysis checks that no
  post-burn-in sample has weight 0).
* M3 Association of two 8-nt strands in a 20 su box is a rare event: unbiased (all weights 1) at 40 C, 1e6 steps, no native
  base pair formed although the strands encountered each other several times (COM distance 2.0 su at the best
  approach). Driving 0 -> 1 with weight ratio 1e2 failed in 2e5 steps and succeeded with 1e5 in 2e6 steps. Consequence:
  the flat-histogram adaptation by iteration from both sides does not converge by itself (the dissociated runs stay in
  state 0); windows with hard walls and driven pools (ladder) are used for the pre-production weights, and run lengths of 1e8
  steps and more are needed (cost: section 4 of the REPORT).

## 3. What must be avoided or checked for RNA2 (each with a status)
1. `hb_cutoff` of `meta_coordination`: not used here (VMMC `bond` uses the interaction's HB term). OK.
2. Hard-coded FENE window in `_particle_particle_bonded_interaction_n3_VMMC` (R0 = 0.7525 oxDNA1 / 0.7564 oxDNA2, 396-419).
   For RNA/RNA2 the model has RNA_FENE_R0 = 0.76107. Effect (computed): the mismatch is 0.0086; the Boltzmann factor
   of the RNA FENE term at the edge of the oxDNA1 window is (1 - x^2/delta^2)^(eps/2T) with x = 0.25 - 0.0086, eps = 2, T = 0.1034
   (310 K): (1 - 0.9325)^9.66 = 1e-11. Negligible; the energy itself is the interaction's own FENE. MEASURED check:
   `check_energy_every` compares the tallied energy with a from-scratch one (see S3 go/no-go).
3. `extrapolate_hist` stacking constants (RECON S5 flagged them wrong for RNA). Computed here: the histogram uses
   d(stacking)/dT = e_stck * FACT/(BASE + T*FACT). The RNA seq-dependent file has `ST_T_DEP = 1.97561` with
   eps_ij(T) = eps_ij (1 + T ST_T_DEP), i.e. the relative slope 1/(1/ST_T_DEP + T) with 1/ST_T_DEP = 0.506173;
   the histogram uses BASE/FACT = 1.3448/2.6568 = 0.506173 (oxDNA1) and the RNA average constants give 0.506159.
   Relative slopes agree to 1e-5 at 280-350 K (relative slope at T=0.0937, 0.1034, 0.1167: true 1.66702, 1.64049, 1.60546; histogram 1.66702, 1.64049, 1.60546), so the stacking part is exact for the
   shipped parameter files, for DNA (oxDNA1 seq-dep: STCK_FACT_EPS = 0.18, (1-0.18)/(9*0.18) = 0.506173) and for RNA.
   The remaining inexactness for RNA2/DNA2 is the Debye-Huckel term: lambda depends on T
   (`RNAInteraction2.cpp:50`: lambda = factor sqrt(T/0.1)/sqrt(salt)) and the histogram ignores it.
   Decision: for RNA2 use direct runs at each temperature, never `extrapolate_hist` for the reported numbers.
4. PT_VMMC and `meta_*` forces: not used.
5. OP files: write pair lists from the PDB-derived true pairs (index order of the topology), never the
   geometry-based Q of an earlier run. G-U pairs count only if the HB energy < -0.1 (checked on frames).
6. Zero-weight start (M2) and `safe_weights` (default true: every state needs a line; the range check accepts index up to
   size+2, so a mis-sized file can be read without error; the parser also fails on a missing state).
7. `small_system = 1` is an N^2 algorithm with O(N^2) memory: fine for N <= ~100 (all systems here), not for origami.
8. `restart_step_counter = 1` and `print_conf_interval` are mandatory keys; `lastconf_file` is the last configuration; a
   restart needs `conf_file`, a new histogram per chunk (the driver writes one histogram per chunk and the analysis
   works on the series, so no `init_hist_file` is needed).
9. `energy.dat` per-particle energy columns: U/N. The tally check in the move loop is one-sided
   (`_U - U_from_tally > 1e-4`, end of the move loop), so a tally that is too HIGH compared with the from-scratch energy would not be flagged; the independent
   check of S3 compares VMMC frames with the energy of MD/MC backends.
