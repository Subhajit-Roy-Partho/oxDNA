# Umbrella sampling with window exchange (`oxDNA_umbrex`)

`oxDNA_umbrex` runs **replica-exchange umbrella sampling** (Hamiltonian replica exchange over umbrella windows) with the MD backends, on CPU or GPU,
with one MPI rank per window. The existing umbrella sampling of the VMMC backend ([](umbrella_sampling.md)) has no exchange between windows, and `PT_VMMC` only exchanges temperatures.
Window exchange helps when the collective variable is not the only slow degree of freedom: a replica that is stuck in a window can leave it through its neighbours.

## Method

Each rank *r* simulates the unbiased model plus a harmonic restraint on the distance $s$ of two particles,

$$U_w(s) = \tfrac{1}{2} k_w (s - c_w)^2 ,$$

where the window $w$ of the rank changes during the run. After a block of `umbrex_block_steps` MD steps all ranks share their value of $s$ (one number each) and
adjacent windows $a$, $b$, occupied by the replicas $i$ and $j$, swap with probability

$$\min\left(1, e^{-\Delta}\right),\qquad \Delta = \beta\,[U_a(s_j) + U_b(s_i) - U_a(s_i) - U_b(s_j)] .$$

Only the restraint energies enter: the unbiased energies cancel. Configurations and velocities stay with their rank; only the centre and the stiffness of the restraint are exchanged.
Even pairs $(0,1),(2,3),\dots$ are attempted after even blocks and odd pairs $(1,2),(3,4),\dots$ after odd blocks. All ranks take the same decisions from a stateless random stream
seeded by (`umbrex_seed`, block), so nothing but the values of $s$ has to be communicated and a restart needs no random-number state.

The restraint is a **symmetric pair of `mutual_trap` forces** (one on each particle) created by the program. A single `mutual_trap` is not a valid restraint: in MC and VMMC the moves of the reference particle do not see it
and in MD it is not conservative. On the GPU the new `r0` and `stiff` are copied to the device by the existing `apply_changes_to_simulation_data()` path at the first step after a swap.

The distance $s$ is the one used by the trap, with the minimum image convention if `umbrex_pbc = true`.

## Choosing the windows

For a flat free-energy profile the swap acceptance of neighbours depends only on $z = \Delta c \sqrt{\beta k}$, where $\Delta c$ is the spacing of the centres: $z = 1.0, 1.5, 2.0, 2.5$ gives acceptances of about $0.48, 0.29, 0.16, 0.08$.
Use $z \lesssim 1.5$. The windows must also be stiff enough for the mean of $s$ to follow the centre where the free energy changes quickly. A jump of the restraint centre must not produce a force that the model cannot take
(bond length errors): the exchange moves the centre by one spacing, so keep $k\,\Delta c$ of the order of a few $k_BT$ per length unit.

## Running

```
mpirun -n <number of windows> oxDNA_umbrex input
```

The executable is built with `-DMPI=ON` (and `-DCUDA=ON` for GPUs; start several ranks per GPU with NVIDIA MPS). `input` is an ordinary MD input file (any `interaction_type`, `thermostat`, `backend = CPU|CUDA`)
without external-force keys for the restraint, plus the keys below. Output files of rank *r* go to `<umbrex_outdir>/rank_<r>/` through `output_prefix`.

| key | meaning |
|---|---|
| `umbrex_pair = p, q` | particles whose distance is restrained and is the collective variable |
| `umbrex_pbc = true` | minimum-image distance (default true) |
| `umbrex_centers = c0, c1, ...` | window centres, one per rank (simulation units) |
| `umbrex_stiff = k` or `k0, k1, ...` | stiffness (energy per length squared); one value or one per window |
| `umbrex_block_steps`, `umbrex_blocks` | MD steps between exchange attempts, total number of blocks |
| `umbrex_equil_blocks` | blocks at the beginning without exchange (logged with phase 0; default 0) |
| `umbrex_ramp_blocks` | move the restraint centre linearly from the distance of the starting configuration to the window centre during the first n blocks (default 0; n <= umbrex_equil_blocks). Use it when seeds start far from their windows: a sudden pull of a few kT per length unit on a terminal nucleotide can break the bonded neighbours |
| `umbrex_seed` | seed of the shared exchange stream (default 1); the MD seed is `seed` + rank |
| `umbrex_rule` | `metropolis` (default). `signflip` is a deliberately wrong rule for negative controls, `never` gives independent windows |
| `umbrex_ckpt_every`, `umbrex_keep_ckpt` | checkpoint period in blocks (default 20) and number of checkpoints kept (default 3) |
| `umbrex_outdir` | run directory (default `umbrex_run`) |
| `umbrex_seed_conf` | optional starting configuration of the replica that starts in window *r*, `%d` is replaced by *r* |
| `umbrex_other_forces_file` | optional further external forces (for example a user potential) appended to the restraint |
| `umbrex_log_energy` | log the interaction energy per block (default true) |
| `umbrex_monitor_<n> = name type key=value ...` | extra scalars logged per block: `distance pair=i:j`, `mean_distance pairs=i:j,k:l`, `pair_count pairs=i:j,... cutoff=0.6 a1max=-0.5 base_offset=0.4` (pairs with base-site distance below the cutoff and $\mathbf a_1 \cdot \mathbf a_1$ below `a1max`) |

`steps` is not needed. The temperature `T` of the input sets $\beta$.

## Output and restart

In `umbrex_outdir`:

* `series_rank<r>.dat`: one line per block, `block window phase cv <monitors> [energy]`; `window` is the window the value was sampled in, `phase` 0 for equilibration blocks.
* `assign.dat`: window of every replica after the exchange of each block. `swaps.dat`: every attempted swap (windows, replicas, $\Delta$, probability, outcome). `stats.json`: acceptance per pair, the swap identity $\langle e^{-\Delta}\rangle$ per pair (equal to 1 for equilibrium samples, but a noisy estimator: informational only), window-space round trips.
* `ckpt_rank<r>_<block>.{conf,state}`: checkpoints. To restart, run the same command again: the newest block that **all** ranks have is resumed, the series files are truncated to it and the MD seed changes. `SIGTERM` makes all ranks write a checkpoint at the end of the current block and stop.

The series can be analysed with `examples/OXPY_UMBREX/analyze_umbrex.py` (MBAR, WHAM, bootstrap, convergence gates; numpy/scipy) or any other tool that reads columns.
Each rank in one window is a different MD process, so the sampling of one window is the sequence of the values of $s$ of the replicas that visited it, not a single trajectory.

## Tests

* `make test_umbrex` (or `./umbrex_selftest`): unit tests of the exchange rules, without MPI: numbers of the Python reference implementation (`examples/OXPY_UMBREX/umbrex_core.py`), label invariance, detailed balance counted on exact joint-state draws,
  a toy with an analytic answer, and the negative control with the sign-flipped rule, which must be detected.
* `examples/OXPY_UMBREX/toy`: two non-interacting particles with a user potential for which the distribution of $s$ in every window is known exactly (`make_toy.py`, `eval_l0b.py`).

## Performance notes (measured on phx, 2026-12-29; short benchmarks, see `PROTOCOL_umbrex.md` and the lane report)

* The exchange itself is cheap: one `MPI_Allgather` of a few doubles per block, a few microseconds of arithmetic, and, on CUDA, the copy of the new trap parameters through `apply_changes_to_simulation_data()` (0.35 ms per window change for 1,000 particles, 3.5 ms for 8,000). On CPU the per-block overhead of the whole exchange stage was 20 microseconds (12 ranks, 200-step blocks).
* What costs time on the GPU is the copy of the whole configuration back to the host at the end of every block (needed to measure the distance): 4.7 ms per block for 1,000 particles, 34 ms for 8,000 (V100). Choose `umbrex_block_steps` so that a block takes at least ten times longer than this copy (about 2,000 steps or more for 8,000 particles).
* Several windows per GPU: start the ranks as separate CUDA processes under NVIDIA MPS (`nvidia-cuda-mps-control -d`, with `CUDA_MPS_PIPE_DIRECTORY` on a node-local disk, not on a parallel file system, and the MPS variables passed to the ranks, for example `mpirun -x CUDA_MPS_PIPE_DIRECTORY -x CUDA_MPS_LOG_DIRECTORY`). A 32-nucleotide RNA complex on a V100 ran 8 windows in 25.6 s against 22.8 s for one window (89 % parallel efficiency), 12 windows in 27.0 s (84 %); without MPS two ranks already ran 3.5 times slower per rank.
* Small systems do not need a GPU: the 32-nucleotide complex runs at about 1.2e4 steps/s per CPU core and 5e3 steps/s per GPU process (launch-bound), so a V100 with 12 windows replaces about 5 cores. At 1,000 particles one GPU process is 9 times faster than one core, at 8,000 particles 39 times.
