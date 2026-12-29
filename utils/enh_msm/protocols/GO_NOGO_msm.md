# GO_NOGO_msm.md: checklist before the DNA hairpin production (2026-12-28)

| id | check | result (MEASURED) | status |
|---|---|---|---|
| G1 | unit and synthetic tests of utils/enh_msm (known T, non-Markov negative control, stuck data, adaptive benchmark) | 43 passed, about 35 s on 1 core (commit 59b928ed) | pass |
| G2 | engine smoke: DNA2 MD of the hairpin, exit 0, sensible energy, observables written; relaxation of examples/HAIRPIN initial.conf needed (raw conf fails the bonded-neighbour check, MEASURED) | relaxed with max_backbone_force 5, dt 0.0005, 2e6 steps; pilot 8 runs x 1e7 steps all exit 0 | pass |
| G3 | engine hb_list stem count vs independent geometric count (base-site distance < 0.6, 1200 frames) and engine end-to-end vs python | Pearson 0.994, exact agreement 0.91, max abs diff 3; e2e max abs diff 5e-5 | pass |
| G4 | end-to-end pipeline on the real engine (seed round 8 runs + 2 adaptive rounds x 6 runs, 3e4 steps, local subprocess runner, resume state written) | ran, 240 frames, state.pkl written | pass |
| G5 | a run started from a stored frame reproduces the start features (hb, e2e of the step-0 row vs the pilot row) | 8 of 8 identical (max abs diff 0) | pass |
| G6 | stuck flags on real pilot data (sets F: hb >= 4.5, U: hb <= 1.5): one-sided data; two sides without crossing; one melting + one folding event | flagged in all three (set_unvisited/few_crossings; disconnected/few_crossings; few_crossings), see gonogo_local.txt | pass |
| G7 | resources: ringtail load 22-30 (shared), planned 20 cores <= 24, nice 19; disk: /home2 4.6 TB free; no other user's job touched | | pass |
| G8 | not exercised: OxpyRunner (oxpy cannot be built on ringtail/local), CUDA | declared untested in the report | accepted |

Known limitations accepted before data: (i) MD time is the oxDNA thermostat dynamics (not physical time; John thermostat makes it
diffusive, time scales are in steps); (ii) the pilot shows folding events of about 5e6 steps at 310 K, i.e. 20 times the 3e5-step run
length, so the question of this stage is exactly whether short runs plus adaptive starts can recover the populations; (iii) 8 direct runs
of 2e8 steps may be too short for a converged reference, which the reference gate of PROTOCOL_msm.md section 6 handles.

Decision: GO for the DNA hairpin production (2026-12-28, after commit of PROTOCOL_msm.md).
