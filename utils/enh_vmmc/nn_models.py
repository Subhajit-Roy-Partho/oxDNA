"""Nearest-neighbour reference thermodynamics for the VMMC-umbrella controls (lane VMMCUMB).

DNA duplex and hairpin: SantaLucia (1998) unified parameters, typed in here and cross-checked
against Biopython (Bio.SeqUtils.MeltingTemp.DNA_NN3) in tests/test_nn_models.py.
Units: dH in kcal/mol, dS in cal/(mol K).  Strand concentrations in mol/L.

Reference: J. SantaLucia Jr., PNAS 95, 1460-1465 (1998), DOI 10.1073/pnas.95.4.1460.
Salt: dS(Na) = dS(1 M) + 0.368 * N * ln[Na+], N = (number of phosphates in the duplex)/2 = n_bp - 1.
"""
import math

R = 1.9872e-3  # kcal/(mol K)

# (dH, dS) for the 5'-XY-3'/3'-X'Y'-5' stack; keys are the 5'->3' dinucleotide of ONE strand
_NN = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0), "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9), "CC": (-8.0, -19.9),
}
_INIT_GC = (0.1, -2.8)
_INIT_AT = (2.3, 4.1)
_SYM = (0.0, -1.4)
_COMP = {"A": "T", "T": "A", "G": "C", "C": "G"}


def revcomp(s):
    return "".join(_COMP[c] for c in reversed(s))


def duplex_dH_dS(seq, na_molar=1.0):
    """dH (kcal/mol), dS (cal/mol/K) of association of seq with its reverse complement, salt-corrected."""
    seq = seq.upper()
    dH = dS = 0.0
    for i in range(len(seq) - 1):
        h, s = _NN[seq[i:i + 2]]
        dH += h
        dS += s
    for end in (seq[0], seq[-1]):
        h, s = _INIT_GC if end in "GC" else _INIT_AT
        dH += h
        dS += s
    if seq == revcomp(seq):
        dH += _SYM[0]
        dS += _SYM[1]
    dS += 0.368 * (len(seq) - 1) * math.log(na_molar)
    return dH, dS


def duplex_K(seq, T_kelvin, na_molar=1.0):
    """Association constant K = [AB]/([A][B]) in 1/M for two DIFFERENT strands (non self-complementary)."""
    dH, dS = duplex_dH_dS(seq, na_molar)
    dG = dH - T_kelvin * dS * 1e-3
    return math.exp(-dG / (R * T_kelvin))


def duplex_Tm(seq, c_each, na_molar=1.0):
    """Tm (K) for equimolar non-self-complementary strands of concentration c_each each (CT = 2 c_each)."""
    dH, dS = duplex_dH_dS(seq, na_molar)
    ct = 2.0 * c_each
    return dH * 1e3 / (dS + 1.9872 * math.log(ct / 4.0))


def duplex_fraction(seq, T_kelvin, c_each, na_molar=1.0):
    """Infinite-system fraction of strands in duplex at c_each each (solves K c (1-f)^2 = f)."""
    r = duplex_K(seq, T_kelvin, na_molar) * c_each
    b = 1.0 + 1.0 / (2.0 * r)
    return b - math.sqrt(b * b - 1.0)
