# Literature round 2: what it changes (lead synthesis, 2026-12-29)


| topic | finding | what we do with it | confidence |
|---|---|---|---|
| Hairpin gate | oxDNA / oxDNA2 hairpins melt about 2-3 K BELOW SantaLucia NN at 0.5 M Na+ (about 7 K at 0.1 M, 6-nt loop) | The VMMC hairpin (about +14 K ABOVE its NN value) points to a bug, a wrong NN reference or bad sampling, not to model bias. New gate (lead/R3 judgement, not published): pass <= 3 K, warn 3-5 K, fail > 5 K at 0.5 M; to be written as a dated amendment before new data | quotes verified |
| Coordinates | No published committor test for hairpin closing or kissing-complex docking in oxDNA/oxRNA/TIS. A base-pair count alone was insufficient for oxDNA2 duplex hybridisation (TPT study) | 2D coordinate: intra-stem bp count x inter-loop bp count or loop distance, tested by committor. VMMC order parameters support this directly | judgement |
| Metadynamics/OPES | No OPES/metadynamics for CG nucleic acids validated against long unbiased runs; no PLUMED coupling for oxDNA. One oxDNA WT-metaD implementation exists (Kaufhold 2022, ACS Nano, Zenodo code, GPL-3.0, Python driver) | Do not build in-engine metaD yet (R2 recommends it first; I defer it until the VMMC 2D route is tested, because VMMC umbrella with base-pair order parameters is the established oxDNA route) | judgement |
| FFS | Continuing flux = first crossings of lambda0 since leaving A, divided by total time; equality with a restart flux is not stated anywhere | Follow-up lane: recount existing trajectories, toy with exact rate, then oxDNA | judgement |

Gaps: no measured NN hairpin error over loop 3-6 / stem 4-8 / salt; no Kd for the 1KIS complex; no replica-count rule for large assemblies.
