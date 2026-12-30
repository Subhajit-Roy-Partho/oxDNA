# Enhanced-sampling programme: results, including what failed (2026-12-30)

These are working reports. Read the UPDATE / ERRATUM block at the top of a page before using any number in its body; older text is kept on purpose.

| Lane | Branch | Status |
|---|---|---|
| Umbrella exchange ([UMBREX.md](UMBREX.md)) | enh/umbrella-exchange | tool works on small controls; no RNA structure converged (start-dependent), so no docking free energy is reported |
| Forward flux ([FFS.md](FFS.md)) | enh/ffs-rna | bug found (stage trials drew new velocities, rates biased low), fixed; all earlier TAR and DNA2 rates WITHDRAWN; bond stage still not reproduced |
| Markov state models ([MSM.md](MSM.md)) | enh/msm-adaptive | negative result: no MSM arm agrees with direct MD on a DNA hairpin |
| VMMC umbrella ([VMMC.md](VMMC.md)) | enh/vmmc-umbrella | duplex control passes; pre-registered hairpin gate FAILS; RNA2 not run |

Literature notes: [LITERATURE_2026-12-29.md](LITERATURE_2026-12-29.md) (drafted by small-model agents, partly checked).
