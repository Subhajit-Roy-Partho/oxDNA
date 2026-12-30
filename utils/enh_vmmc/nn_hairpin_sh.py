#!/usr/bin/env python3
"""SantaLucia-Hicks two-state hairpin Tm through primer3-py (reference of amendment A-R3b).

usage: nn_hairpin_sh.py SEQ_5to3 [Na_mM]    Note: old-style oxDNA topologies list strands 3'->5'; reverse first.
"""
import sys

import primer3

seq, na = sys.argv[1].upper(), float(sys.argv[2]) if len(sys.argv) > 2 else 500.0
r = primer3.calc_hairpin(seq, mv_conc=na, dv_conc=0, dntp_conc=0)
print("Tm_C %.2f dH_cal %.0f dS %.2f" % (r.tm, r.dh, r.ds))
