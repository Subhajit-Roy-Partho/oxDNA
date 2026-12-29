# Addendum (2026-12-28, before S3 production): TAR hairpin A of 1KIS in oxRNA2, FFS at 350 K

System: strand 1 (16 nt, GAGCCCUGGGAGGCUC, PDB stem pairs 0-15, 1-14, 2-13, 3-12, 4-11, loop 5-10) cut from the PDB-derived stock 1KIS model used by the oxRNA lanes
(`examples/FFS_MD_RNA2/extract_1kis_hairpin.py`), RNA2, salt 0.125 M, sequence-dependent parameters, mismatch_repulsion off, MD with john thermostat (dt 0.003, newtonian_steps 103,
diff_coeff 2.5), T = 350 K. Order parameter `nb` = number of the 5 PDB stem pairs with hydrogen-bond energy < -0.1 (`bond` OP; checked against hb_list for RNA2 in the S2 test).

Scouting (MEASURED, before this addendum, ringtail, 4-9e6 steps each; not used for any estimate): from the PDB-derived start the stem is formed at 330/350 K (nb mostly 5, never 0) and stays so for the
run; at 310 and 365 K nb = 0 from the first output on and stays 0 (3 runs at 365 K x 2.4e7 steps); from the three nb = 0 end states at 350 K no refolding in 1e7 steps each. So both basins
are metastable at 350 K on the 1e7-step scale and a brute-force K cannot be measured: FFS in both directions gives k_close and k_open, K = k_close / k_open.

Interface rule (S3 rule 3, simplest case): the order parameter is an integer between 0 and 5, so the interfaces are its levels; A is separated from L0 by one level (the nb = 1 band in
closing, nb = 3 in opening) to avoid the dithering of the S1 adjacent design.
* closing: A: nb <= 0; L0: nb >= 2; L1: nb >= 3; L2 = B: nb >= 4. Start: end state of a 350 K run from nb = 0 (unf350_s1.dat).
* opening: A: nb >= 4; L0: nb <= 2; L1: nb <= 1; L2 = B: nb <= 0. Start: the PDB-derived configuration (formed in the 2e5-step warm-up).
Production: 4 replicas x 8 walkers, 4 flux cycles per walker, flux budget 4e8 steps per walker, warm-up 2e5, trials per replica 2000 per stage, 60 shots x 40 configurations committor at L1.
If the flux budget ends with zero crossings the result is reported as an upper bound 3/T. No interface or budget is changed after seeing data.

Cross-check of K: none available at the time of writing (VMMC lane has no output; own VMMC test run not completed). Result without it is "rates measured, K not independently confirmed".
