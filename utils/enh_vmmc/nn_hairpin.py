#!/usr/bin/env python3
"""Nearest-neighbour-model estimate of a DNA (or RNA) hairpin folded fraction with ViennaRNA (lane VMMCUMB).

DNA: Mathews 2004 DNA parameters (SantaLucia and Hicks, Annu. Rev. Biophys. Biomol. Struct. 33, 415 (2004), are
the same NN framework), loaded with RNA.params_load_DNA_Mathews2004().  RNA: Turner 2004 (ViennaRNA default).
Quantities (per temperature):
  Z               full partition function (open chain = 1)
  P_native(k)     probability that all native stem pairs are formed (hard constraint, Z_c/Z)
  P_open          1/Z
  dG_ens          -RT ln(Z-1)   free energy of 'any structure' relative to the open chain  (kcal/mol)
Salt: ViennaRNA's md.salt (mol/L); the default 1.021 M is the Turner standard state.
"""
import argparse
import json
import math
import sys


def hairpin_pf(seq, stem_pairs, T_c, dna=True, salt=None):
    import RNA
    if dna:
        RNA.params_load_DNA_Mathews2004()
    else:
        RNA.params_load_RNA_Turner2004()
    md = RNA.md()
    md.temperature = T_c
    if salt is not None:
        md.salt = salt
    fc = RNA.fold_compound(seq, md)
    _, gfe = fc.pf()
    Z_total = math.exp(-gfe / (0.0019872 * (T_c + 273.15)))
    fc2 = RNA.fold_compound(seq, md)
    for (i, j) in stem_pairs:           # 0-based -> 1-based
        fc2.hc_add_bp(i + 1, j + 1, RNA.CONSTRAINT_CONTEXT_ALL_LOOPS | RNA.CONSTRAINT_CONTEXT_ENFORCE)
    _, gfe_c = fc2.pf()
    kT = 0.0019872 * (T_c + 273.15)
    Zc = math.exp(-gfe_c / kT)
    Zt = math.exp(-gfe / kT)
    return dict(T_c=T_c, Z=Zt, P_native=Zc / Zt, P_open=1.0 / Zt, dG_ens=-kT * math.log(max(Zt - 1.0, 1e-300)),
                dG_native=-kT * math.log(Zc), kT=kT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--pairs", required=True, help="i-j,i-j,... 0-based")
    ap.add_argument("--temps", required=True, help="comma list of degrees C")
    ap.add_argument("--rna", action="store_true")
    ap.add_argument("--salt", type=float, default=None)
    a = ap.parse_args()
    pairs = [tuple(int(x) for x in p.split("-")) for p in a.pairs.split(",")]
    out = [hairpin_pf(a.seq.upper().replace("U", "T") if not a.rna else a.seq.upper(), pairs, float(t), dna=not a.rna, salt=a.salt)
           for t in a.temps.split(",")]
    json.dump(out, sys.stdout, indent=1)
