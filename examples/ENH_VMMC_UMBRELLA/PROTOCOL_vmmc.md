# PROTOCOL_vmmc.md : native VMMC umbrella lane (VMMCUMB), branch enh/vmmc-umbrella

Written 2026-12-28, BEFORE any production data. Tags: MEASURED (run in this lane), REPORTED (literature / docs, not
re-run), HYPOTHESIS (threshold or proposal fixed here). Rules: <WORK>/COMMON.md, plan:
<WORK>/plan/PLAN.md sections 3 and 4. Any change after this commit is a dated amendment (section 9),
never a silent edit.

## 0. Engine, tools, provenance
* Engine: master f36f1f3a, CPU double build `<REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA`
  (md5 6af58c3a1d1c1d412a14e31b16b4ee15, ringtail). No engine source change is used for S1 and S2.
  Any engine fix needed later (S3) goes on this branch with a test and a default-unchanged flag (amendment A-S3).
* Tools (this branch, `utils/enh_vmmc/`): `vmmc_tools.py` (WHAM/MBAR on a discrete state space, tau_int,
  Chodera equilibration, block bootstrap), `vmmc_analysis.py`, `vmmc_driver.py` (restartable chunked driver),
  `adapt_weights.py`, `pool_pilot.py`, `nn_models.py` (SantaLucia 1998, cross-checked with Biopython
  `DNA_NN3`), `nn_hairpin.py` (ViennaRNA 2.7.2, Mathews 2004 DNA parameters), `confio.py`. Unit tests with negative
  controls in `utils/enh_vmmc/tests/`. md5 of the tool files is recorded in GO_NOGO_vmmc.md at the production start.
* Compute: ringtail, `nice -n 19`, at most 16 concurrent processes for this lane (cap 24; shared host, load ~30-40);
  never touch other users' processes. Budget cap for the whole lane: 1000 core-hours (S1 about 20, S2 about 15,
  S3 about 60, S4 the rest). Cost is recorded per chunk (wall and CPU seconds) and reported as CPU-seconds per
  window-million steps.

## 1. What the native umbrella does (read from VMMC_CPUBackend.cpp, MEASURED by reading; details in S0_NOTE)
The bias is applied per trial move: `pprime *= weight/oldweight` (lines 1405-1408), so the biased ensemble is
p_b(s) proportional to p(s) w(s); weights are plain acceptance factors (>= 0; 0 = hard wall; the current state's
weight must be > 0). The histogram output holds the raw count, the reweighted count (sum 1/w) and, optionally,
the temperature-reweighted counts. The order parameter is tracked incrementally; `check_ops()` runs only at
start-up, so its drift is checked here by an independent from-scratch series (gate G2).

## 2. Common rules
A1 Pre-production adaptation. Flat-histogram weights are obtained from pilot/adaptation runs (funnel pilots for
   frame pools, window runs, iterative reweighting). Their data are discarded and NEVER enter a reported number;
   they may only set weights, temperatures to bracket and start frames. Weights are frozen before production and
   copied into each run directory (`weights.txt`).
A2 Production design: runs are tagged by start side (S1: `assoc`/`dissoc`; S2 `folded`/`unfolded`; S4 `docked`/
   `undocked`), >= 3 seeds per side per temperature, chunks of 2e6 steps (restartable), energy/OP series every 500
   steps (internal OP state and weight), from-scratch OP series every 5000 steps, C++ histogram every chunk
   (equilibration_steps = 2e6 for the first chunk only). Burn-in is NOT a fixed fraction: Chodera equilibration
   detection per run on the state series (E2).
A3 Estimators: state probabilities from WHAM on the thinned series after burn-in (primary); MBAR on the same
   samples (cross-check); C++ reweighted histogram `rdata` compared with the series estimate (engine
   consistency, descriptive); errors by circular block bootstrap with blocks >= 2 tau_int, 200 resamples.
   Temperature dependence: direct runs at the listed temperatures; `extrapolate_hist` output is used only to test
   the extrapolation against the direct runs (see hazards in S0_NOTE: constants are right for DNA, wrong for RNA).
A4 Gates (PLAN section 4), as implemented in `vmmc_analysis.py`, numeric definitions:
   E1 two-sided: for each (system, T) the pooled `assoc` and `dissoc` sets agree: |<s>_A - <s>_B| <= 2 sqrt(SEM_A^2 +
      SEM_B^2) AND KS(p_A, p_B) <= 0.2 (KS on the ordered states). Need >= 2 runs per side. All windows (temperatures)
      must pass (PLAN: >= 90 % of windows; with 3 temperatures this means all).
   E2 burn-in by Chodera; drift = |mean_half2 - mean_half1| of the post-burn-in state of the pooled runs; pass if
      drift <= 2 SEM_diff. AMENDMENT TO PLAN WORDING: PLAN says "<= 1 SEM"; a 1-SEM threshold on a difference of two
      halves fails a true-equilibrium series in about a third of cases (a one-sigma window of a Gaussian difference), so
      the z-score drift/SEM_diff is always reported and the gate is z <= 2.
   E3 ESS >= 50 per state used in a free energy, counted on series thinned by 2 tau_int (summed over runs); every run
      >= 20 tau_int long after burn-in.
   E4 95 % percentile interval of every reported dG <= 2 kT; error plateau: bootstrap SEM at block lengths 4, 8, 16
      tau_int within a factor 1.3 of each other.
   E5 halves and seed groups: |dF(s)| <= 2 kT pointwise on states with ESS >= 30; |dG_WHAM - dG_MBAR| <= 0.5 kT;
      overlap matrix: not applicable for a single flat-weight window (reported as N/A); in S4 it is computed.
   E6 threshold robustness of the reported dG: S1 bound thresholds n >= 1, 2, 3; S2 folded thresholds n >= 2, 4, 6
      (primary 4); S4 thresholds given in A4 amendment. All within 2 kT.
   E7 coordinate adequacy (committor): NOT evaluated in S1-S3 (needs shooting runs; FFS lane); stated as such. S4: only
      if the budget allows, otherwise "coordinate not shown sufficient".
   E8 not applicable (no exchange in this lane).
   E9 controls: S1 and S2 must reproduce the reference within the tolerances of sections 3.1 and 3.2, and the
      negative controls of section 4 must be detected; otherwise T2/T3 are not started (no-go).
A5 Failures are reported as inconclusive with the numbers. Budgets or run lengths are not extended after seeing data
   without a dated amendment in GO_NOGO_vmmc.md; the one extension pre-registered here: if E3 is the ONLY failing
   gate in a set and the shortfall is a factor < 2, the run length of that set may be doubled once (the decision
   depends on the gate, not on the free-energy value).
A6 Sealed benchmarks and the fastDNA/fastRNA test splits are not read. RNA structures come from the oxRNA2
   development pool (`data/pdb_panel.json`: "Small exploratory PDB panel ... not a curated blind benchmark"); the
   `benchmark/` subfolders of other repos are not opened.

## 3. Systems and references

### 3.1 S1 / T1 control B1: DNA 8-bp duplex (examples/VMMC_MELTING)
* Model: oxDNA1 (`interaction_type = DNA`), sequence-dependent parameters (`oxDNA1_sequence_dependent_parameters.txt`,
  identical to the example's seq.txt, MEASURED by diff). Strands 5'-CCCGCCGC-3' (0-7) and 5'-GCGGCGGG-3' (8-15),
  8 native pairs (0-15, ..., 7-8); box 20 su cubic: one strand of each kind per box, c_box = 1/(N_A V) =
  3.3585e-4 mol/L (su = 0.8518 nm). A (single-line) caveat: the OP counts only native pairs; misregistered
  complexes belong to state 0.
* OP: `bond`, 8 native pairs, states 0..8. Windows: single global flat weights adapted per temperature (A1);
  if the frozen-weight validation shows that the two sides do not cross (E1 impossible), production falls back to
  overlapping windows {k,k+1} (hard walls by zero weights) with starts from the common frame pool, by amendment.
* Temperatures: 66, 72, 78 C direct runs (3 seeds x 2 sides each, 3e7 steps per run, 18 runs); extrapolated
  temperatures 62-82 C are used only to test the extrapolation.
* Observable: K(T) = [P(n >= 1)/P(n = 0)] / c_box in 1/M (`n >= 1` primary); ratio r = K c_box; infinite-system
  duplex fraction f solves f/(1-f)^2 = r; Tm = T at which K c_box = 2 (f = 1/2), by interpolation of ln K against 1/T
  through the direct temperatures. dG = -RT ln K.
* Reference (computed, not fabricated): SantaLucia 1998 unified NN (typed in `nn_models.py`, equal to Biopython
  `DNA_NN3` in the unit test): dH = -64.6 kcal/mol, dS(1 M) = -168.5 cal/mol/K for this sequence; salt correction
  dS += 0.368 (n-1) ln[Na+]. Primary reference [Na+] = 0.5 M (oxDNA1 is salt-independent, my recollection is that it is
  parametrised to correspond to 0.5 M; NOT verified in this lane, so the 1.0 M value is reported too).
  Strand concentration c_each = c_box. Tm_NN(0.5 M) = 71.3 C, Tm_NN(1 M) = 74.6 C at c = 336 uM (the analysis script
  recomputes with the exact c_box).
* E9 tolerance (HYPOTHESIS, fixed now): |Tm_sim - Tm_NN(0.5 M)| <= 5 K, and dG(T) in the bracket temperatures within
  1 kcal/mol is reported (not gating).

### 3.2 S2 / T1 B3: DNA hairpin (examples/HAIRPIN)
* Model: oxDNA1 sequence-dependent, 5'-GCGTTGCTTCTCCAACGC-3' (18 nt), stem 6 pairs (0-17, 1-16, 2-15, 3-14, 4-13,
  5-12), loop 6 nt. Box 50 su (single strand).
* OP: `bond` over the 6 stem pairs, states 0..6 (native pairs only). Folded := n >= 4 (primary); E6 uses 2, 4, 6.
* Starts: `unfolded` = the shipped extended conformation (n = 0, MEASURED), `folded` = n = 6 configuration made by a
  funnel pilot at 40 C (A1). 3 seeds x 2 sides per temperature, 3e7 steps per run.
* Temperatures: chosen from the adaptation pilot to bracket P(n = 6) = 1/2, 3-4 temperatures spaced 8 K (listed in
  GO_NOGO before the production start).
* Reference: ViennaRNA 2.7.2 partition function with Mathews 2004 DNA parameters (`nn_hairpin.py`): P_native(T) =
  Z(all six stem pairs enforced)/Z; at 50/60/65/70/75/80 C: 0.632/0.263/0.118/0.041/0.012/0.003 (MEASURED here with
  the default salt 1.021 M); NN half-point ~54 C.
* E9 tolerance (HYPOTHESIS): temperature at which P(n = 6) = 1/2 within 8 K of the NN half-point; the whole curve
  ln[P(6)/(1-P(6))] vs T is compared and reported. The NN model has no oxDNA-specific fraying, so a larger tolerance than S1
  is used.

### 3.3 S3 / T2: RNA2 (details and checks in S0_NOTE; the S3 protocol amendment A-S3 is committed before its production)
Systems: B2 RNA duplex (examples/RNA_DUPLEX_MELT; note its topology uses numeric base types, i.e. no real sequence, so
a letter-sequence duplex is used for the NN reference), and one RNA2 hairpin with a known PDB stem from the oxRNA2
development pool. RNA-correct order parameter: native stem pairs counted by the interaction's own hydrogen-bonding
energy (the VMMC `bond` OP calls the active interaction's HB term, so it is model-correct; the `hb_cutoff`
hazard is in the metadynamics code, not here); verified by comparing the OP bond count with `hb_list` on frames
(gate G2-RNA). Salt via `salt_concentration`. FENE window and extrapolation constants documented in S0_NOTE.
Gates and negative controls as S1/S2; the NN reference is ViennaRNA Turner 2004.

### 3.4 S4 / T3: RNA2 kissing complex 1KIS and at least two more structures
Coordinates from PDB-derived pairs (R2_trap: stem A 5 pairs 0-15,1-14,2-13,3-12,4-11; stem B 5 pairs 16-31,17-30,
18-29,19-28,20-27; kissing 6 pairs 5-26,6-25,7-24,8-23,9-22,10-21): stem count S (10 pairs), kissing count K (6 pairs),
loop-loop distance (`mindistance` of the 6 kissing pairs). Two more structures from the development pool, chosen
from small hairpins with a PDB-defined stem (2KOC UUCG tetraloop, 1ZIH GCAA tetraloop) because the pool has no other
kissing complex; justification and the exact OPs go into amendment A-S4 BEFORE its first production chunk.
Standard-state correction explicit: dG_0 = dG_box - kT ln(c_box/c_0) with c_box = 1/(N_A V), c_0 = 1 M.
Seeds for windows from both sides drawn from a common frame pool made by funnel pilots from the docked PDB-derived
start (down) and an undocked start (up).

## 4. Negative controls (a deliberately wrong rule must be detected)
N1 estimator: using the raw biased histogram instead of WHAM (tool test) is off by > 1 kT (unit test, toy chain).
N2 two-sidedness: a chain separated by a wall cannot pass E1 (unit test KS > 0.2); in production a run set with
   hard walls on one side is analysed as a deliberately one-sided set and must fail E1 (done in analysis, recorded).
N3 reference: a Tm that ignores the CT/4 factor, or c_box x 10, moves Tm_NN by > 3 K (unit test; so a wrong box is
   detectable against the reference).
N4 OP bookkeeping: an OP file with a wrong pair list (non-native pairs) must produce a different state series than
   the native-pair list on the same frames (done in S2 on frames).
N5 reference-side: Biopython/ViennaRNA cross-checks of the NN code (done in unit tests).

## 5. Outputs and recording
Raw outputs on ringtail `~/oxdna_enh_vmmc/<system>/runs/...` and mirrored (energy.dat, op_series.dat, last_hist.dat,
run.json, input) under `<WORK>/runs/vmmc-umbrella/<system>/`. Final report
`<WORK>/vmmc-umbrella/REPORT.md`.

## 9. Amendments (dated)
(none yet)

## A-R2 (2026-12-29, round 2; written BEFORE any round-2 data) : repair of the two DNA controls
Diagnosis from round-1 data (MEASURED): B1 production weights had w(1)/w(0) = 2.3e5, while the {0,1} link study at 72 C
(R = 1000, both starts) gives P(1)/P(0) = 7.15e-5, i.e. a balanced ratio of about 1.4e4: state 0 was under-weighted
about 16-fold. In B3 the weights likewise under-weighted state 0 (55 C: biased count ratio n=1 / n=0 about 270).
No engine fault is implied by this.
Design:
1. B1 umbrella: order parameters (bond 0..8, mindistance of the 8 native base-site pairs, interfaces 1.5, 3, 5). Weights
   from pre-production only (round-1 data and a state-0 distance pilot). Temperatures 66, 72, 78 C, 6 starts per side
   (assoc / dissoc), up to 1e8 steps per run. State 0 = sum over all distance bins (the estimator marginalises).
2. B3 umbrella: order parameter unchanged (bond 0..6); weights = inverse of the round-1 state probabilities of the same
   temperature (round-1 data used for weights only). Temperatures 67, 70, 73 C, 6 starts per side.
3. Independent reference runs without any bias (all weights 1): B1 at 72 C in a 14 su box (K is box-independent to
   leading order; c_box from the 14 su volume), 8 starts per side, 1e8 steps; B3 at 67 and 70 C, 3 starts per side,
   8e7 steps. Burn-in by Chodera per run; errors from the spread of per-run estimates and from block bootstrap.
4. Consistency check (new, fixed now): umbrella and unbiased ln K (B1, 72 C) and ln[P(n>=4)/P(n<4)] (B3, 67 and 70 C)
   agree within 2 combined standard errors. A check with fewer than 10 observed transitions in the pooled unbiased
   runs is "not determined", not a pass.
5. Gates E1-E6 and E9 are UNCHANGED, including the pre-registered hairpin reference (ViennaRNA Mathews-2004 DNA) and
   the 8 K tolerance. A different reference is only PROPOSED (A-R3) and is not used for a verdict until adopted.
6. A run set in which state 0 is not reached from every "assoc"/"folded" run and left by every "dissoc"/"unfolded" run
   is reported as not converged.

## A-R3 (PROPOSED 2026-12-29, NOT ADOPTED; written before round-2 data, but after seeing round-1 data)
Disclosure: round-1 sweeps (B3, 55 to 73 C) were seen before this text. The pre-registered hairpin reference used
ViennaRNA's `dna_mathews2004` set, which gives the 6-nt hairpin loop an enthalpy of -16.7 kcal/mol
(hairpin_enthalpies, n = 6). SantaLucia and Hicks 2004 (doi 10.1146/annurev.biophys.32.110601.141800), footnote to
Table 4: "All loop dH parameters are assumed to equal zero"; loops longer than 4 add a terminal-mismatch increment
(eq. 10); salt: dS(Na) = dS(1 M) + 0.368 (N/2) ln[Na+], N = phosphates. Proposed reference: SantaLucia-Hicks two-state
hairpin with the Table 1 stacks, loop n = 6 dG37 = +4.0 (dH = 0), [Na+] = 0.5 M, N/2 = 5, terminal mismatch bracketed
between none and dG37 = -1.23 kcal/mol with dH = 0 to -5 kcal/mol (the paper does not tabulate the hairpin mismatch
set), observable = temperature of P(n >= 4) = 1/2 (two-state folded = stem at least partly formed; P(n = 6) reported
alongside), tolerance 8 K unchanged. To be confirmed against <WORK>/lit/round2/R3_reference_thermo.md.

## A-R3b (2026-12-29, PROPOSED; written after round-1 data, BEFORE any round-2 data was read)
Corrections and replacement proposal for the hairpin reference (supersedes A-R3; pre-registered E9 of section 3.2 stays
on record and both verdicts are reported).
* Strand direction: `hairpin18.top` is old-style topology, listed 3'->5'. The simulated strand is therefore
  5'-CGCAACCTCTTCGTTGCG-3' (section 3.2 quotes the file string as 5'->3', which is wrong).
* Reference R: primer3 `calc_hairpin` (SantaLucia and Hicks two-state, terminal mismatch included), mv = 500 mM, no
  divalent/dNTP, for that sequence: Tm = 69.8 C (dH -47.3 kcal/mol, dS -137.9 cal/mol/K). Hand check with Table 1
  stacks + loop 6 (+4.0, dH 0) without mismatch: 66.5 C. Code: utils/enh_vmmc/nn_hairpin_sh.py.
* Observable: temperature where P(n >= 4) = 1/2 from ln K against 1/T of the direct temperatures; P(n >= 1) and
  P(n = 6) alongside.
* Verdict (from lit/round2/R3_reference_thermo.md): |Tm_sim - R| <= 3 K pass, 3 to 5 K warn, > 5 K fail. oxDNA is
  reported (Ouldridge 2011, doi 10.1063/1.3552946; Sulc 2012, 10.1063/1.4754132) to sit about 3 K below the SL hairpin Tm.
* Additional reference independent of VMMC and of any weight: plain unbiased MD (CPU, john thermostat, dt 0.005,
  newtonian_steps 103, diff_coeff 2.5) at 62, 66, 70 C, from folded and unfolded starts. Agreement rule as A-R2 item 4.

## A-R4 (2026-12-29 evening; written AFTER reading the B3 umbrella and the first unbiased B3 results)
Disclosure: the check of A-R2 item 4 at 67 C is outside 2 combined SE (umbrella ln[P(n>=4)/P(n<4)] = 0.49, first
unbiased set -0.03 +- 0.15, 6 runs); at 70 C it agrees. One extension, fixed now: 12 further unbiased runs at 67 C
(6 per start side, new seeds, 8e7 steps, same settings). The check is judged once on all 18 runs together; the first
6-run result stays on record. No further extension.

## A-R5 (2026-12-29 night; written after reading the MD reference, BEFORE reading the time-step scan)
Observation: MD (dt 0.005) is less folded than VMMC (umbrella and unbiased) at 66 and 70 C, by about 1.3 in
ln[P(n>=4)/P(n<4)] (A-R2 item 4 rule fails for MD). Its potential energy per nucleotide at fixed state n = 0 is 0.023
higher than VMMC and its kinetic temperature 0.6 % above 3T. Hypothesis: time-step discretisation error.
Test: dt = 0.001, 0.002, 0.003, 0.005 at 70 C, 4 runs each, equal simulated time 5e4, from the unfolded start; compare
mean U of state-0 samples (first 20 % dropped) with the VMMC value (-0.5540). Rule: if dt = 0.001 agrees with VMMC
within 2 standard errors (run-to-run) and dt = 0.005 does not, the MD reference is repeated with dt = 0.002 at 70 C
(8 runs) and judged by A-R2 item 4; the dt = 0.005 result stays on record. If dt = 0.001 still disagrees with VMMC,
the VMMC sampler or the MD setup is not validated and RNA production stays blocked.

## A-R6 (2026-12-30; written after the A-R5 scan and the 45 C tests, BEFORE the new MD data)
Results so far: the A-R5 70 C scan is inconclusive (run-to-run SE 0.01 per nucleotide against a gap of 0.023), so its
rerun condition is not met. At 45 C (folded), single-particle MC (-1.2393 +- 0.0035) and Langevin MD at dt 0.001
(-1.2373 +- 0.0032, K/3T 1.001) agree with VMMC (-1.2404 +- 0.0008); john-thermostat MD shows K/3T 1.004 to 1.011
and higher U at dt 0.005 (-1.221 +- 0.013), not significantly. So the VMMC sampler is supported by an independent MC
sampler and the john/dt-0.005 MD reference is suspect, not proven wrong.
Test fixed now (not covered by the A-R5 rule): the 70 C MD reference is repeated once with thermostat = langevin,
dt = 0.003, 4 folded and 4 unfolded starts, 5 h wall each, and judged by A-R2 item 4 (2 combined SE against the
umbrella value -0.179, thr 4). The john result stays on record. No further MD reruns in this round.

## A-R7 (2026-12-30): A-R3b ADOPTED by the project owner
Disclosure: adopted AFTER the round-2 data and both verdicts had been read, so this is not a pre-registered test.
From now on the hairpin reference is that of A-R3b (SantaLucia-Hicks, primer3, 69.8 C; observable P(n >= 4) = 1/2).
B3 under A-R3b: 69.2 C, PASS. B3 under the pre-registered E9 (ViennaRNA, P(n = 6) = 1/2): about 65.3 C against about
54.8 C, FAIL; that result stays on record. Adoption changes only the E9 reference: gate E1 still fails at 73 C.
An independent check on new sequences with references fixed in advance is a separate hairpin panel.
