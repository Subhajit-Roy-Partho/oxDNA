# GO_NOGO_msm_rna2.md (2026-12-28)

| id | check | result (MEASURED) | status |
|---|---|---|---|
| R1 | RNA2 hairpin A runs under stock oxRNA2 MD in master f36f1f3a (relaxation of the PDB conformation, 1e7-step pilots at 300-420 K, exit 0) | yes; raw PDB conf needs relaxation (max_backbone_force 5, dt 0.0005) | pass |
| R2 | engine hb_list on RNA2 vs independent geometric count (1172 frames) | Pearson 0.995, exact 0.96, max abs diff 2 | pass |
| R3 | C++ oxDNA_msm adaptive driver and analysis exercised on the DNA hairpin (real engine smoke, resume, GPU-slot and commands-launcher tests with a fake binary) | see REPORT | pass |
| R4 | feasibility: pilot folding events | 0 refolding events in 8e7 steps; melting at 370-380 K | the campaign tests whether adaptive starts can overcome this; expected outcome "not applicable" |
| R5 | resources: DNA stage still running (12 workers), RNA stage 2 x 6 workers + 4 direct = 16, total 28 > 24 | RNA arms use 4 workers each (8) + 4 direct: 24 total until the DNA arms end | pass with 4 workers per arm |

Decision: GO for the RNA2 hairpin campaign (arms with 4 workers each).
