# OXPY_UMBREX: restrained umbrella sampling with window exchange (MD, oxpy)

oxDNA master only has temperature exchange (`PT_VMMC`, `examples/OXPY_REMD`). This example adds exchange of **umbrella windows**
(Hamiltonian replica exchange, "replica-exchange umbrella sampling") for MD with oxpy: one rank per harmonic window on the distance of two
particles; after each block of MD steps neighbouring windows swap their parameters (`r0`, `stiff`) with probability
`min(1, exp(-Delta))`, `Delta = beta [U_a(s_j) + U_b(s_i) - U_a(s_i) - U_b(s_j)]`. Configurations stay with their ranks.
Protocol, gates and the validation record of the research programme this was written for: `PROTOCOL_umbrex.md`, `GO_NOGO_umbrex.md`.

## Files

| file | content |
|---|---|
| `umbrex_core.py` | exchange rule, stats, restartable driver, symmetric-trap helpers, comm back ends (MPI, threads, processes); numpy only |
| `umbrella_rex.py` | oxpy driver (`OxpyEngine`) |
| `umbrex_analysis.py`, `analyze_umbrex.py` | WHAM, MBAR, overlap, bootstrap, gates E1-E8, standard-state correction |
| `test_umbrex_core.py` | pytest: toy with analytic answers, detailed balance, negative controls, restart |
| `toy/` | engine toy inputs (two non-interacting particles, user potential) and `make_toy.py` |

## The restraint must be a symmetric pair

`mutual_trap` acts on one particle only. A single entry is not a valid restraint in MC/VMMC (moves of the reference particle never see it:
MEASURED variance 0.329 instead of 0.0108) and is non-conservative in MD (crash after ~1.5e5 steps). `umbrella_rex.py` always writes two entries
(`symmetric_mutual_trap_text`) and `check_symmetric_traps` refuses a forces file in which a trap lacks its mirror. The energy of the pair restraint is
`0.5 k (d - r0)^2`, counted once (the `force_energy` observable counts it twice).

## Usage

```
# one rank per window, mpi4py
mpirun -n 16 python3 umbrella_rex.py input config.json
# without MPI: 16 processes on one node (several GPU processes per GPU: use NVIDIA MPS)
python3 umbrella_rex.py input config.json --comm local
python3 analyze_umbrex.py run:docked run2:undocked --bins 0 18 36 --bound-r 3.0 --box-L 80 --rt-low 2 --rt-high 12
pytest -q test_umbrex_core.py
```
`config.json` keys are documented in the docstring of `umbrella_rex.py`. A run is restarted by running the same command again.
Window design: neighbour swap acceptance for a flat profile depends on `z = spacing * sqrt(beta k)` (z = 1.0, 1.5, 2.0, 2.5 gives 0.48, 0.29, 0.16, 0.08); use z <= 1.5.

## oxpy additions

`oxpy.core.forces.MutualTrap` (`r0`, `stiff`, `rate`, `stiff_rate`, `PBC`, `ref_particle`, `particle_id`, `ref_particle_id`):
`for f in manager.config_info().forces: f.r0 = ...` between two `manager.run()` calls (on CUDA the values are copied to the GPU at the next `run`).

## Limits

MD only (MC/VMMC exchange would need the PT_VMMC extension). The exchange needs one float per rank per block; the CV must be exactly the distance the trap uses.
The thermostat of the example inputs is not a physical dynamics: only equilibrium quantities are meaningful.
