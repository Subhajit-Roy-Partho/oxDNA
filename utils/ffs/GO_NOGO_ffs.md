# FFS lane go / no-go checklist (2026-12-28); each item is ticked with its evidence before the production step it gates

| # | check | gates | status 2026-12-28 | evidence |
|---|---|---|---|---|
| G1 | ffs_core flux, stage probabilities and rate agree with exact toy values (4 se) | all production | GO | `python3 -m pytest -q utils/ffs/test_ffs.py` (toy, 17 tests incl. restart reproducibility) |
| G2 | negative controls detected (wrong back rule, unreachable interface, start outside A, committor slow hidden variable) | all production | GO | same test file |
| G3 | engine adapter: stop-condition naming, max_steps without event, release/persist, same seed same result, unsupported interaction aborts | oxDNA runs | GO (needs `OXDNA_BIN`) | `OXDNA_BIN=<build>/bin/oxDNA python3 -m unittest test_ffs.TestOxDNAEngine` on ringtail |
| G4 | oxDNA built from this branch (FFS_MD throws for unsupported interaction types) | oxDNA runs | GO | ringtail `~/oxdna_enh_ffs/build/bin/oxDNA` |
| G5 | S1a pass rule fixed before data (z <= 2.5 for flux, P1..P4, rate) | S1 production | GO | PROTOCOL_ffs.md section S1 |
| G6 | restart (resume) of flux and stages reproduces the uninterrupted run | all production | GO | `TestRestart` |
| G7 | RNA2 FFS_MD equals MD energies; nb equals hb_list | S2/S3 production | GO | `TestRNA2FFS` (OXDNA_BIN), `test/RNA/FFS_MD_RNA2` quick level, both on ringtail 2026-12-28 |
| G8 | independent cross-check available (VMMC/unbiased MD K) | S3 rate ratio | NO-GO for K (not available); rates only | REPORT.md section 5 |
| G9 | committor shots >= 50 per configuration, >= 30 configurations | S3 verdict | GO (60 shots x 40 configurations) | PROTOCOL_ffs_addendum_tar.md |
| G10 | compute budget and load check on ringtail (<= 24 threads, nice, load < 80) | each launch | per launch | `uptime`, `ps` before each launch |
