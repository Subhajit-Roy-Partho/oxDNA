import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import nn_models as nn


class TestNN(unittest.TestCase):
    def test_against_biopython(self):
        try:
            from Bio.SeqUtils import MeltingTemp as mt
            from Bio.Seq import Seq
        except ImportError:
            self.skipTest("Biopython not installed")
        for seq in ("CCCGCCGC", "GCGTTG", "ATGCATGCAA", "CGCGAATTCG"[:9]):
            if seq == nn.revcomp(seq):
                continue
            c = 336e-6
            tm_bio = mt.Tm_NN(Seq(seq), nn_table=mt.DNA_NN3, dnac1=c * 1e9, dnac2=c * 1e9, Na=1000, saltcorr=0)
            tm_me = nn.duplex_Tm(seq, c, 1.0) - 273.15
            self.assertAlmostEqual(tm_bio, tm_me, places=2, msg=seq)

    def test_fraction_half_at_Tm(self):
        seq, c = "CCCGCCGC", 336e-6
        tm = nn.duplex_Tm(seq, c, 0.5)
        self.assertAlmostEqual(nn.duplex_fraction(seq, tm, c, 0.5), 0.5, places=6)

    def test_negative_control_wrong_concentration(self):
        # a Tm that ignores the CT/4 factor must disagree by > 3 K (the check must be able to fail)
        seq, c = "CCCGCCGC", 336e-6
        dH, dS = nn.duplex_dH_dS(seq, 1.0)
        wrong = dH * 1e3 / (dS + 1.9872 * __import__("math").log(2 * c))
        self.assertGreater(abs(wrong - nn.duplex_Tm(seq, c, 1.0)), 3.0)


if __name__ == "__main__":
    unittest.main()
