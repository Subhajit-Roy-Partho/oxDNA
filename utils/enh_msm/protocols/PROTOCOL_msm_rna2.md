# PROTOCOL_msm_rna2.md: short runs + MSM + adaptive sampling, stock oxRNA2 hairpin (stage 2)

Written 2026-12-28 (lane MSM), committed BEFORE any RNA2 production run. Pilot data (feasibility only) exist and are
used only to choose the temperature and the seed runs. Tags MEASURED / HYPOTHESIS. Thresholds are fixed now.

## 1. Question
Is a short-run MSM applicable to RNA2 hairpin folding, i.e. can 3e5-step runs from adaptively chosen starts give
both-direction folded <-> unfolded transitions, a Markovian discretisation and populations that agree with direct long runs?
The expected answer from the pilot is NO (see 3); the campaign is the pre-registered test of that expectation, with the same
gates as the DNA stage, and the verdict "not applicable" is reported as a result, not hidden.

## 2. System (development structure, no sealed split)
* PDB 1KIS (development pool, <REVIEWS>/R2_trap/data/pilot/1KIS_stock_s00): hairpin A = nucleotides 0-15
  GAGCCCUGGGAGGCUC, true stem pairs from the PDB (R2 report): (0,15), (1,14), (2,13), (3,12), (4,11); loop 5-10. Topology hpA.top,
  start structure = the PDB-derived 1KIS conformation, relaxed by MD (max_backbone_force 5, dt 0.0005, 1e6 steps).
* Stock oxRNA2 of master f36f1f3a (CPU build on ringtail), `interaction_type = RNA2`, `use_average_seq = false`, sequence-dependent
  parameters rna_sequence_dependent_parameters.txt, `salt_concentration = 0.5`, MD with the John thermostat (as the DNA stage), dt 0.003,
  `T_force_value = true` because the transition lies above the 100 C limit of the salt-dependent parametrisation (373 K): this is itself
  a finding (the stock model hairpin with a 5-bp GC-rich stem is stable up to 370 K).
* kissing complex 1KIS (two hairpins docked by 6 loop-loop pairs): NOT run in this stage. Association of two hairpins in a box is a
  bimolecular rare event on a time scale far beyond the pilot hairpin folding (which is already unobserved in 8 x 1e7 steps); a
  short-run MSM would be uninformative and is judged infeasible without a result of this stage.

## 3. Pilot (MEASURED, <WORK>/msm/rna2/pilot, 1e7 steps each, from a folded and from a 450 K-melted start)
Folded start: stem hb mean 4.96 (300 K), 4.95 (320), 4.89 (340), 4.63 (360), 4.63 with 92 % of frames hb >= 4 (370), 1.05 with 17 % (380:
melts), 0.00 (390), 0.14 (420). Unfolded start: hb 0 in all 8 runs, no folding event at any temperature (zero U -> F events in 8e7 steps).
Hence folding is slower than 1e7 steps (> 30 x the run length) while melting starts at 370-380 K. Production T = **375 K** (between the
last stable and the first melting pilot temperature).
Native reference (RMSD feature): medoid of the 1895 frames with 5 of 5 stem bonds of the 300 K pilot run (native.conf, md5 1b751b14...,
mean RMSD to the other folded frames 0.234 su). G3 (MEASURED): engine hb_list stem count vs a geometric base-site count (< 0.6 su),
1172 frames: Pearson 0.995, exact agreement 0.96.

## 4. Campaign (tool: oxDNA_msm, mode adaptive, C++)
* Seed data: the 9 pilot runs at 360, 370, 380, 390, 420 K (both starts, 360 K folded only), frames every 5000 steps.
* Two arms at equal budget, T = 375 K, each 4 rounds x 200 runs of 3e5 steps (frames every 5000 steps, 60 frames per run), 100 clusters
  (refitted every round on 3 features [stem hb 0..5, end-to-end 0-15, RMSD to native]): `least_counts` and `initial` (cycles through
  the first frames of the seed runs). 800 new runs per arm, 2.4e8 steps per arm. 4 workers per arm.
* Direct reference: 4 runs at 375 K (2 folded starts: native.conf and a 370 K pilot frame, 2 unfolded starts: 370 K pilot frames), 1e8 steps
  each (5 segments of 2e7), observables and configurations every 1e4 steps.

## 5. Analysis and gates (same as the DNA stage, applied with the C++ tool)
Lags 2, 4, 8, 16 frames. Sets from structure: F = clusters with mean hb >= 4.0, U = clusters with mean hb <= 1.5 (robustness: (>= 3.0, <= 2.5),
(>= 4.5, <= 0.5)). Gates M1 (flat timescales), M2 (Chapman-Kolmogorov), M3 (stuck report without errors: >= 10 F<->U transitions each way
at the analysis lag), M4 (dG_FU within 1 kT of the direct runs and inside the combined 95 % intervals, MSM interval width <= 2 kT),
M5 (threshold robustness), reference gate (direct runs show >= 3 F->U and U->F events on average, two-sided agreement within 2 kT).
Verdict rule as in PROTOCOL_msm.md section 7. Failure of M3 (no U -> F transitions) = "short-run MSM not applicable to RNA2 hairpin folding
at this run length", with the observed counts. No threshold, temperature or budget is changed after seeing production data.
