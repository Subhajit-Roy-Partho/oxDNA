#!/usr/bin/env python3
"""RNA duplex association constant from the ViennaRNA (Turner 2004) dimer partition function (lane VMMCUMB).

K(T) = [AB]/([A][B]) in 1/M for two different strands A, B:  K = exp(-(F_cAB - F_A - F_B)/RT), where F_cAB is the free
energy of the 'connected' AB ensemble (at least one inter-strand pair) of RNA.pf_dimer and F_A, F_B those of the single
strands; ViennaRNA's reference state is 1 M (RNA.get_concentrations uses the same relation).  Salt: md.salt (mol/L).
usage: nn_rna_duplex.py SEQA SEQB --temps 50,60,70 [--salt 0.5] [--c-each 3.3585e-4]
"""
import argparse, json, math, sys


def association_K(seqA, seqB, T_c, salt=None):
    import RNA
    md = RNA.md()
    md.temperature = T_c
    if salt is not None:
        md.salt = salt
    kT = 0.0019872 * (T_c + 273.15)
    fa = RNA.fold_compound(seqA, md); _, ga = fa.pf()
    fb = RNA.fold_compound(seqB, md); _, gb = fb.pf()
    fab = RNA.fold_compound(seqA + "&" + seqB, md)
    res = fab.pf_dimer()
    return dict(T_c=T_c, F_A=ga, F_B=gb, F_cAB=res[3], K_per_M=math.exp(-(res[3] - ga - gb) / kT), kT=kT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seqA"); ap.add_argument("seqB")
    ap.add_argument("--temps", required=True); ap.add_argument("--salt", type=float, default=None)
    ap.add_argument("--c-each", type=float, default=None)
    a = ap.parse_args()
    out = []
    for t in a.temps.split(","):
        r = association_K(a.seqA, a.seqB, float(t), a.salt)
        if a.c_each:
            r["r"] = r["K_per_M"] * a.c_each
            b = 1 + 1 / (2 * r["r"]); r["f_duplex"] = b - math.sqrt(b * b - 1)
        out.append(r)
    json.dump(out, sys.stdout, indent=1)
