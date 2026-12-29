# enh_msm: Markov state models from many short oxDNA runs

Stand-alone (numpy + scipy) package for the "many short runs + MSM + adaptive sampling"
protocol of the oxDNA-ENH programme. It does not touch the engine.

```python
import sys; sys.path.insert(0, "<oxDNA>/utils")
import enh_msm as E

disc = E.KMeansDiscretizer(100, seed=0).fit(features)          # features: list of (n_i, d) arrays
dtrajs = disc.assign(features)
its = E.implied_timescales(dtrajs, lags=[1, 2, 5, 10, 20], k=3, n_boot=100)   # bootstrap over trajectories
msm = E.MSM.estimate(dtrajs, lag=10)                          # reversible maximum likelihood
sets = E.metastable_sets(msm, 2)
ck = E.chapman_kolmogorov(dtrajs, 10, sets, k_max=4)          # ck["passed"]
rep = E.stuck_report(dtrajs, 10, sets)                        # rep.ok, rep.flags
```

* `tpt_rates`, `committors`, `mfpt_to_set`: transition path theory for two chosen sets.
* `AdaptiveDriver` with `FunctionRunner` (synthetic), `OxDNARunner` (local `oxDNA` subprocesses) or
  `OxpyRunner` (in-process oxpy; untested here, oxpy was not buildable on the lane hosts).
  Strategies: `least_counts`, `inverse_counts`, `uniform_states`, `population`, `initial`.
* `oxdna_io`: topology (old and new style), configuration/trajectory (plain text) reader and
  writer, `data_output` columns, Kabsch RMSD.

Pre-registered decision rules (see `PROTOCOL_msm.md` of the lane): Chapman-Kolmogorov passes when
`|pred - est| <= 3 sd + 0.01` for every set and k <= 4; implied timescale flat when within
`max(15 %, 2 se)` of its median over the lags used; `stuck_report` errors = disconnected components,
frozen trajectories, unvisited set, fewer than 10 set-to-set transitions in either direction.

Tests: `cd utils/enh_msm && python -m pytest tests` (about 35 s, one core).
