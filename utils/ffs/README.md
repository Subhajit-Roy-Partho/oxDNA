# utils/ffs: forward flux sampling driver (Python reference implementation)

Direct FFS (Allen, Frenkel, ten Wolde 2006) around the oxDNA binary (`sim_type = FFS_MD`, CPU), without oxpy.

| file | content |
|---|---|
| `ffs_core.py` | engine-agnostic algorithm: continuing-flux walkers (rewind at B), restart flux (OXPY_FFS scheme), stage trials, bootstrap over starting configurations, replica combination, committor homogeneity test; every finished unit is appended to a jsonl file, so runs resume |
| `oxdna_engine.py` | runs the oxDNA binary from a configuration until one of the named stop conditions (OR of AND lists over `bond` / `mindistance` order parameters) holds |
| `toy_chain.py` | lattice toy with exact flux, stage probabilities, rate, committor |
| `bf_rates.py` | brute-force rates and equilibrium ratio from long unbiased trajectories with FFS-style labelling |
| `run_ffs.py` | TOML-driven CLI: `run_ffs.py config.toml flux|stages|committor|report [--deadline S]` |
| `test_ffs.py` | tests incl. negative controls (`python3 -m pytest -q test_ffs.py`; set `OXDNA_BIN` for the oxDNA tests) |
| `PROTOCOL_ffs.md`, `GO_NOGO_ffs.md` | pre-registered rules and checklist |

Example configuration: `examples/FFS_MD_RNA2/` (RNA2 hairpin) and the S1 configs of the lane report.

Rules worth remembering
* The first condition list is the state A, then `L0`...`Ln` (`Ln` is B). Keep A separated from L0 (several length units or a band of order-parameter values): with A adjacent to L0 every
  re-entry across the A boundary is counted as a new crossing and the flux is dominated by dithering bursts (the continuing flux then differs from the first-arrival flux of
  `flux.mode = "restart"`).
* Use >= 4 replicas; the error of the rate that does not assume binomial statistics is the spread over replicas (`combined_replicas`).
* `FFS_MD` aborts for interactions other than DNA, DNA2, DNA3, RNA, RNA2 (and the `_nomesh` variants of the DNA ones).

Validation status (read before using the numbers)
* Passed: exact lattice toy (flux, stage probabilities, rate, committor within 4 standard errors), negative controls (wrong back-leg rule, unreachable interface, hidden slow variable are all detected), C++ port equals the Python reference.
* Only partly reproduced: the DNA hairpin reference of `examples/OXPY_FFS` (restart flux, same interfaces): flux, P1-P3 agree, P4 is 3.0 sigma low (13 successes, pre-registered limit 2.5), rate 1.43e-12 +- 0.43e-12 against the reported 2.285e-12. With the standard continuing flux the rate is 24-41 times larger than the example's restart-flux rate, so the two are different quantities; a time-step scan has not been done.
* RNA2 hairpin (1KIS strand 1, 350 K): k_open 4.8e-8 and k_close 4.7e-9 per step, K = 0.098 +- 0.034 (not confirmed independently); the committor test says the stem pair count alone is not a sufficient coordinate. No RNA kissing-complex result.
* CUDA/MPI are not implemented in the FFS tool; the C++ tool `oxDNA_ffs` is CPU only.
