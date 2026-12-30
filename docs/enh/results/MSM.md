# Lane MSM report (branch enh/msm-adaptive, HEAD d2d8e52c)

## UPDATE 2026-12-30 (lead; supersedes conflicting numbers below)
Extended DNA hairpin reference passes its gate: dG_FU = 2.65 kT [2.58, 2.73] (whole-run [2.29, 3.09]). No MSM arm agrees under the pre-registered rules (dG_FU: least_counts 4.23 and 4.06, uniform_states 1.90, population 1.42, initial 1.53). The earlier "uniform_states within 1.3x" and the unfolded->folded time 2.34e7 are withdrawn. The topology is listed 3'->5': the sequence is 5'-CGCAACCTCTTCGTTGCG-3'. M3 counting and set-threshold bugs fixed (Amendments 2 and 3, PROTOCOL_msm.md). Values rechecked with results/amend/summarise.py.


Saved by the lead from the lane agent's returned text (its own write was refused). Lead spot-checks: `oxDNA_msm --selftest` on ringtail: SELFTEST OK, 0 failures; dG_FU of the four DNA hairpin arms re-read from results/dna_analysis_final/*.txt: least_counts 4.06 [3.71, 4.38], uniform_states 1.90 [1.63, 2.35], population 1.42 [1.06, 1.92], initial 1.53 [0.79, 2.71], direct 2.72 (all match the table below). The rest is the lane's own account.

## Verdict
The short-run MSM is NOT validated on either hairpin at these budgets. On synthetic chains it works and its negative controls fail where they should. On the real DNA hairpin adaptive sampling was not better than the simple baselines; on the RNA2 hairpin it found about 9.5x more folding windows but the estimate stays not applicable/marginal. The 1KIS kissing complex was not run (judgement: docking is a bimolecular rare event beyond hairpin folding that was not yet observed).

## Built
* Python package utils/enh_msm/ (numpy/scipy only): k-means, count matrix, reversible MLE, implied timescales with bootstrap, Chapman-Kolmogorov test, committor/MFPT, stuck-data flags, least-counts adaptive driver (local-subprocess and in-process oxpy runners; the oxpy runner was never run).
* C++ tool oxDNA_msm (src/oxDNA_msm.cpp, src/MSM/*, CMake target, make test_msm, docs/source/msm.md): reuses oxDNA input_file parser and exceptions, own Jacobi eigen-solver and LU, no Python at run time; reads oxDNA trajectories, RMSD, projects direct long runs onto the clusters, drives adaptive campaigns (CPU slots, GPU slots with several runs per GPU, job-array launcher). Hook test/lane_tests.sh.

## Validation
* 49 Python tests pass (synthetic chains with known T; the non-Markovian hidden-cycle chain fails CK at lag 1 and 2 in 8 of 8 cases and passes at lag 10). Funnel-chain adaptive benchmark (mean |log10 pi error|): least_counts 0.25, uniform_states 1.16, population 5.45, initial 6.38; on a Langevin double well (6 kT barrier) strategies not separable.
* C++ selftest 16/16 (CK and stuck-data negative controls included). C++ vs Python on the same oxDNA data (240,000 frames): features 5e-12, eigenvalues 4e-10, implied timescales 2e-8 relative, stationary distribution 2e-11, dG 4e-9, CK predictions 9e-10; bootstrap errors agree statistically (different random streams). phx smoke jobs CPU 23440770 and CUDA 23440772 pass (selftest, adaptive smoke with 2 runs per GPU, analyse).
* Two bugs found in real use and fixed: a platform-flaky negative control (failed on phx x86, replaced); run seeds beyond oxDNA 32-bit seed range (regression test added).

## Speed (shared host, load 40-100: indicative)
Profile: reversible MLE dominated; SQUAREM acceleration cut map evaluations from 45,074 to 321 at the same optimum; Python MLE for 100 states 6.2 s to 0.1 s; C++ lag-8 analysis 54 s to 13.5 s. Synthetic 200,000-frame set: Python 36.5 s, C++ 1 thread 8.7 s (4.2x), 4 threads 3.6 s (10x). Real data, 2000 runs (240,000 frames, RMSD streamed): 38.9 s on 3 threads (Python 118 s for three of its stages). No GPU throughput measured; for 16-32 nt systems a GPU process is only 0.4-0.55 of a CPU core (ENV lane), so a CPU farm is better for hairpin-sized systems.

## DNA 18-nt hairpin at 340 K (four arms, each 2000 runs x 3e5 steps = 6e8 steps; 8 direct runs of 2e8 steps)
| arm | dG_FU kT (95 %) | MFPT F->U (steps) | MFPT U->F (steps) |
|---|---|---|---|
| least_counts | 4.06 [3.71, 4.38] | 1.14e6 | 4.42e7 |
| uniform_states | 1.90 [1.63, 2.35] | 6.60e6 | 3.14e7 |
| population | 1.42 [1.06, 1.92] | 1.12e7 | 3.69e7 |
| initial | 1.53 [0.79, 2.71] | 2.04e7 | 7.64e7 |
| direct (8 x 2e8) | 2.72 [2.54, 2.93] | 6.30e6 | 2.34e7 |
Direct folded-start runs give 2.08, unfolded-start runs 4.22. No arm passes the dG agreement gate (within 1 kT, overlapping intervals): deviations from direct 1.35 (least_counts), 0.82 (uniform_states), 1.30 (population), 1.19 (initial) kT. Every arm fails the transition-count gate (>= 10 F<->U transitions each way). Markovianity gates fail for least_counts; only `initial` reaches a lag (16) where all pass. least_counts is not converged (3.73, 3.75, 4.06 kT at 1000, 1400, 2000 runs). The direct reference fails its own gate (sides differ by 2.14 kT vs limit 2; 2.5 F->U and 2.0 U->F events per run vs 3 required), so the comparison is inconclusive; by the pre-registered rule least_counts is not applicable. MFPTs of uniform_states are within 1.05x (F->U) and 1.3x (U->F) of direct (reported, not a gate). Cost 0.32 core-h (6e6 steps) per discrete state, about 31.7 core-h per arm.

## RNA2 hairpin A of 1KIS at 375 K (development structure, stock oxRNA2)
Pilot: 0 refolding events in 8e7 steps over 300-420 K; the stable stem needed the 100 C temperature limit overridden. Two arms of 809 runs plus 4 direct runs of 1e8 steps (C++ driver): least_counts dG_FU 2.15 [1.66, 2.78] (6 F->U / 19 U->F windows); initial 2.80 [2.19, 4.12] (10 / 2); direct 3.36 [2.88, 4.01] (6 F->U, 4 U->F events). least_counts: not applicable (6 F->U windows, need 10; 1.21 kT from direct with disjoint intervals). initial meets flatness, CK and dG gates but has only 2 U->F windows: marginal. The adaptive arm found about 9.5x more folding windows than initial.

## Deviations / limits
SQUAREM MLE and CK replicate handling changed after the DNA protocol commit (differences at 1e-8; point estimates unchanged). The DNA production used the Python driver (launched before the C++ request); the RNA campaign and all final analyses used the C++ tool. The Python analysis script was not run on the full arms (threshold-robustness check M5 not computed for them). RNA direct-run hysteresis thresholds (hb >= 4 and <= 1) were chosen after the RNA protocol was written. The VMMC-umbrella cross-check was unavailable. Single realisation per arm, one temperature per system, coarse discretisation (3 features, 100 clusters).

## Files / commands
Under <WORK>/msm/: PROTOCOL_msm*.md, GO_NOGO_msm*.md, results/{dna_analysis_final,dna_analysis_round3,dna_analysis_r5,rna2_final,xcheck,bench}, results/tabulate.py. Raw runs on ringtail <REMOTE_HOME>/oxdna_enh_msm/{prod340,direct_T340,rna2/prod375,rna2/direct_T375,analysis_final,xcheck_final,bench}. Build: `cmake <oxDNA> && make -j8 oxDNA_msm`; test `oxDNA_msm --selftest` or `make test_msm`; Python tests `cd utils/enh_msm && OXDNA_MSM=<oxDNA_msm> python -m pytest tests`; phx: `bash <env tools>/lane_build_test.sh msm <worktree> cpu cuda`. Adaptive campaign resume: `oxDNA_msm input` with the same workdir resumes from runs.list. No jobs running.
