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
* The first condition list is the state A, then `L0`...`Ln` (`Ln` is B). A next to L0 is allowed for the continuing flux (it matches unbiased MD), but then many crossings belong to
  one encounter. `flux.mode = "restart"` (the scheme of `examples/OXPY_FFS`) is not the FFS flux and must not be used for a rate.
* Stage trials keep the velocities of the stored configuration (`stages.refresh_velocities = false`, the default since 2026-12-29). New velocities bias the stage probabilities low.
* Use >= 4 replicas; the error of the rate that does not assume binomial statistics is the spread over replicas (`combined_replicas`).
* `FFS_MD` aborts for interactions other than DNA, DNA2, DNA3, RNA, RNA2 (and the `_nomesh` variants of the DNA ones).

Validation status (read before using the numbers)
* Passed: exact lattice toy (flux, stage probabilities, rate, committor within 4 standard errors), negative controls (wrong back-leg rule, unreachable interface, hidden slow variable are all detected), C++ port equals the Python reference.
* Against unbiased MD of the DNA2 hairpin pair (32 x 6e7 steps, `PROTOCOL_ffs_addendum_rate.md`): the continuing flux agrees; with velocities kept all three distance-stage probabilities and the rate to d <= 2 agree (ratio 0.87 +- 0.10); with redrawn velocities the rate to d <= 2 is low by 6x (A: d > 8) and 2.4x (A: d > 11); the restart-flux scheme is low by 90x. The last stage (bond formation) has no unbiased reference.
* Not reproduced: P4 of `examples/OXPY_FFS` with its own scheme (26/32000 = 8.1e-4 against the reported 0.001535; cause unknown).
* **The RNA2 hairpin results (1KIS strand 1, 350 K: k_open 4.8e-8, k_close 4.7e-9 per step, K = 0.098) were computed with redrawn velocities and are biased by an unknown factor; do not use them.** The committor verdict (stem pair count alone is not sufficient) is a statement about configurations. No RNA kissing-complex result.
* CUDA/MPI are not implemented in the FFS tool; the C++ tool `oxDNA_ffs` is CPU only.
