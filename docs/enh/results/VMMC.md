# Lane VMMCUMB report (branch enh/vmmc-umbrella, nothing pushed)

## UPDATE 2026-12-30 (lead; round 2, supersedes conflicting text below)
Duplex control Tm 70.7 C vs NN 71.3 C: passes. Hairpin pre-registered gate (all 6 pairs, ~65.3 vs ViennaRNA ~54.8 C) still FAILS; proposed replacement A-R3b (>=4 pairs, 69.2 vs SantaLucia-Hicks 69.8 C; lead recomputed 69.8 with primer3) is NOT adopted. E1 fails at 73 C, E2 marginally at 78 C. RNA2 not run. MD with john thermostat at dt 0.005 disagreed with VMMC and Langevin MD (cause not isolated). Sequence is 5'-CGCAACCTCTTCGTTGCG-3'. Branch enh/vmmc-umbrella fe0600cf, not pushed.


Saved by the lead from the lane agent's returned text (its own write was refused). Lead spot-check: from B3_T55.out and B3_T55_python.json: P(n=6) = 0.76511, ln K (folded = n >= 4) = 4.752 with 95 % interval [4.312, 5.203], E6 threshold spread 4.58 kT (fail), E1-E3 pass: matches the numbers below. Everything else is the lane's own account. Raw data: <WORK>/runs/vmmc-umbrella/, analysis outputs <WORK>/vmmc-umbrella/analysis/.

## Verdict
The native VMMC umbrella works and is internally consistent. NEITHER DNA control has passed its known-answer gate (E9), so the RNA2 production (S3, S4: RNA duplex, 2KOC, 1KIS, 1ZIH) was NOT started (no-go recorded in GO_NOGO_vmmc.md). The 1KIS docking free energy and the question whether docked is the equilibrium state are therefore not answered.

## Measured consistency
* Incrementally tracked order parameter equals a from-scratch recomputation in 180,450 of 180,450 samples over all 30 production runs.
* VMMC tally energy equals the MD-backend energy to 6e-6 per nucleotide on 5 RNA2 duplex frames; hb_list native-pair count matched the order-parameter state (weak check: duplex at 8/8 in every frame).

## S1 DNA 8-bp duplex (B1): no K, dG or Tm reported; E9 not evaluated
18 runs of 3e7 steps (T = 66/72/78 C, 3 seeds x 2 sides). The unbound state (n = 0) is almost never sampled: 16 of 18 runs have zero n = 0 samples and no run returns to n = 0 after binding; states 1..8 are sampled flat; the weight of state 0 against state 1 (w(1)/w(0) = 2.3e5) was too high. A link study of the {0,1} window at 72 C (R = 10, 1e3, 1e5, 2e7; both starts) is still running (balanced R between 1e3 and 1e5).

## S2 DNA 18-nt hairpin (B3): simulated hairpin more stable than the NN reference; E9 will probably fail
| T | P(6) | ln K (folded = n >= 4) | NN P(6) |
|---|---|---|---|
| 55 C | 0.765 | 4.75 [4.31, 5.20] | 0.482 |
| 61 C | 0.658 | 2.29 [1.88, 2.94] | 0.242 |
NN reference: ViennaRNA with Mathews 2004 DNA parameters at 0.5 M (salt assumption from memory, 1 M values given alongside). Simulated half-point above 61 C (about 68.5 C extrapolated) vs NN about 54.8 C; pre-registered tolerance 8 K. Gates at 55 C: E1-E5 pass, E6 fails (threshold spread 4.6 kT). At 61 C: E2 fails (drift z = 4.6), E4 fails (plateau ratio 1.36). State 0 visited in 1 of 6 runs at 55 C and 4 of 6 at 61 C (0.3 % and 8 % of probability).

## Method notes
Iterated global flat-histogram weight adaptation does not converge (association is rare: no native pair in 1e6 unbiased steps at 40 C; the failed tool stays in the tree). Pre-production now uses a ladder of driven two-state windows (frame pools from both sides), then overlapping hard-wall windows, then WHAM for global flat weights. E2 uses z <= 2 instead of 1 SEM (PROTOCOL A4). Burn-in by Chodera detection; estimator WHAM cross-checked with MBAR; block bootstrap.

## Hazards found in the native umbrella code (examples/ENH_VMMC_UMBRELLA/S0_NOTE_RNA2_hazards.md); fixed on the branch
* A start state with weight 0 was silently accepted and left: now an error (allow_zero_weight_start = true restores the old behaviour).
* check_ops() ran only at start-up: new key check_ops_every.
* The bonded-neighbour window in VMMC used the oxDNA1 R0 for RNA: now takes the value from the RNA model (edge Boltzmann factor ~1e-11; changes the RNG stream of RNA runs; RNA2 duplex 345 K, 8 seeds x 2e5 steps: U/N -1.432 +- 0.013 old vs -1.418 +- 0.023 new, z = 0.5; a DNA run was bit-identical).
* Smaller: twist order-parameter normalisation, an off-by-one in the bond-list index range check, a warning for extrapolate_hist with Debye-Hueckel interactions. The recon concern about wrong stacking constants in extrapolate_hist for RNA is numerically harmless for the shipped parameter sets; the real inexactness for DNA2/RNA2 is the neglected Debye-length temperature dependence, so RNA2 plans use direct runs per temperature.

## C++ port and tests
Built by CMake, no Python at run time: vmmc_wham (WHAM/MBAR, bootstrap, gates E1-E6, several order parameters) and vmmc_farm (restartable chunked farm with core pinning, nice 19; helpers make-op, make-weights); docs/source/vmmc_umbrella_tools.md. Agreement with the Python reference on 48 window runs: max relative difference of p 2.9e-8, of tau_int 3.2e-8, MBAR vs WHAM 1e-8; on production data pass/fail pattern identical and p equal to 4 digits. Not ported: ladder/pool/window construction and NN/Turner reference scripts (Python glue/oracle). The full repository test suite was NOT run; run were: the new RNA2 quick test (reference value recorded), test/RNA/RNA2_VMMC_UMB/check_umbrella.py (negative controls pass), DNA bit-identity check, utils/enh_vmmc/tests/check_vmmc_energy.py.

## Performance and cost (short measurements)
CPU-s per window-million-steps (user time of 4e4 steps, shared host): DNA 16-nt duplex 139, DNA 18-nt hairpin 152, RNA2 16-nt duplex 202. Production wall: B1 101 s, B3 129 s per million steps; production cost 15.2 core-h (S1), 12.9 core-h (S2). gprof of the RNA2 duplex: no order-parameter or weights hot spot (build_cluster_small 11.8 %, coaxial stacking 10.6 %, cross stacking 8.8 %, Debye-Hueckel 8.7 %). No engine speedup achieved (a profile-guided build gave identical output and time, probably not applied; not investigated). Analysis speedup 3.5x (Python 50.7 s to C++ 14.4 s). No scaling study.

## Not determined
B1 K, dG, Tm and E9 verdicts; S2 E9 verdict (bracket pending); E7 (committor) and the overlap matrix; S3/S4 results. The DIAG lane tool did not exist at the time: the gates are this lane's own implementation and not cross-checked against it.

## Still running on ringtail (own account, niced)
B1 link study of the {0,1} window at 72 C (resume: `cd ~/oxdna_enh_vmmc/B1; ../tools/vmmc_farm run camp_link_T72.txt`); S2 extra temperatures T67 production and T73 window adaptation then production (resume: `cd ~/oxdna_enh_vmmc/B3; ./chain2.sh`; single farm `../tools/vmmc_farm run camp_prod_T67.txt`).

## Commits on enh/vmmc-umbrella
e1ffc1f1 tools, B1/B3 inputs, protocol and go/no-go (before production); 8025bb11 ladder/pre-production, C++ vmmc_wham and vmmc_farm, S0 note, VMMC fixes, GO for S2; d6447a5b GO for S1, tests and docs; cc622344 RNA2 quick-test reference; 0f7e29e0 vmmc_wham with several order parameters, energy/OP consistency check; 6401d136 amendments A-S3/A-S4; 9f355676 entry after first production sets; 997a4542 seed-group parity in E5; 028987b4 unsampled side reporting; d99b052b no-go for S3/S4.

## Round 2 (final, 2026-12-30)

| Control | Simulated melting temperature | Reference | Verdict |
|---|---|---|---|
| Duplex | 70.7 C [70.5, 70.9] | SantaLucia 1998, 0.5 M: 71.3 C | pre-registered 5 K gate: pass |
| Hairpin, all 6 pairs (pre-registered) | about 65.3 C, extrapolated | ViennaRNA DNA set: about 54.8 C | 8 K gate: **FAIL** |
| Hairpin, at least 4 pairs (proposed A-R3b) | 69.2 C [68.9, 69.5] | SantaLucia-Hicks (primer3): 69.8 C | would pass; **not adopted**, written after round-1 data |

* Duplex failure cause: the unbound state was weighted about 16 times too low.
* Still failing: two-sided start test for the hairpin at 73 C (z = 4.9); drift test for the duplex at 78 C (z = 2.03, limit 2).
* MD with the john thermostat at dt = 0.005 gave a less folded hairpin than VMMC and Langevin MD (roughly 4 K). Thermostat and time step changed together, so the cause is not isolated.
* RNA2 production was not run.
