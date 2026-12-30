import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import vmmc_tools as vt


def sample_chain(p, w, n, rng, s0):
    """Metropolis walk on states 0..S-1 (+-1 moves) targeting p*w (what VMMC does with weights)."""
    S = len(p)
    tgt = p * w
    x = np.empty(n, int)
    s = s0
    for t in range(n):
        s2 = s + (1 if rng.random() < 0.5 else -1)
        if 0 <= s2 < S and tgt[s2] > 0 and rng.random() < min(1.0, tgt[s2] / tgt[s]):
            s = s2
        x[t] = s
    return x


class TestTools(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        F = np.array([0, 3.0, 5.0, 6.5, 6.0, 4.0, 2.0, 0.5, 1.5])      # kT, arbitrary double well
        self.p = np.exp(-F)
        self.p /= self.p.sum()

    def test_ar1_tau(self):
        rng = np.random.default_rng(0)
        phi = 0.9
        x = np.zeros(200000)
        for t in range(1, len(x)):
            x[t] = phi * x[t - 1] + rng.normal()
        # tau_int = 0.5 + phi/(1-phi) = 9.5 (in the convention of 0.5 + sum rho_k)
        self.assertAlmostEqual(vt.tau_int(x), 9.5, delta=1.5)

    def test_equilibration_detected(self):
        rng = np.random.default_rng(0)
        x = np.concatenate([np.linspace(8, 0, 2000) + rng.normal(0, .3, 2000), rng.normal(0, .3, 20000)])
        t0, g, neff = vt.detect_equilibration(x)
        self.assertGreater(t0, 1000)
        self.assertLess(t0, 4000)

    def test_wham_two_weight_sets(self):
        S = len(self.p)
        w1 = 1.0 / self.p                    # flat-histogram weights
        w2 = np.exp(0.0 * np.arange(S))     # unbiased (all ones): rarely visits the barrier region
        w2[:] = 1.0
        runs, ids = [], []
        for w, s0 in ((w1, 0), (w1, S - 1), (w2, 0), (w2, S - 1)):
            ids.append(sample_chain(self.p, w, 120000, self.rng, s0))
            runs.append(w)
        counts = np.array([np.bincount(i, minlength=S) for i in ids], float)
        wmat = np.array(runs)
        p, Z = vt.wham_discrete(counts, wmat)
        self.assertLess(np.max(np.abs(np.log(p / self.p))), 0.15)
        # MBAR cross-check, thinned samples
        thin = 20
        ss = np.concatenate([i[::thin] for i in ids])
        sr = np.concatenate([np.full(len(i[::thin]), r) for r, i in enumerate(ids)])
        pm = vt.mbar_discrete(ss, sr, wmat)
        self.assertLess(np.max(np.abs(np.log(pm / self.p))), 0.3)
        self.assertLess(np.max(np.abs(np.log(pm / p))), 0.3)

    def test_negative_control_ignoring_weights(self):
        """using the raw biased histogram instead of WHAM must be wrong by a lot (the check can fail)"""
        S = len(self.p)
        w1 = 1.0 / self.p
        x = sample_chain(self.p, w1, 100000, self.rng, 0)
        raw = np.bincount(x, minlength=S) / len(x)
        self.assertGreater(np.max(np.abs(np.log(raw / self.p))), 1.0)

    def test_stuck_chain_flagged_by_ks(self):
        """two-sided agreement (KS) is large for a chain that cannot cross the barrier"""
        S = len(self.p)
        w = np.ones(S)
        w[3:6] = 0.0                       # a wall (wrong rule): the two sides cannot meet
        a = sample_chain(self.p, w, 20000, self.rng, 0)
        b = sample_chain(self.p, w, 20000, self.rng, S - 1)
        # both stay in their own basin
        pa = np.bincount(a, minlength=S) / len(a)
        pb = np.bincount(b, minlength=S) / len(b)
        self.assertGreater(vt.weighted_ks(pa, pb, np.arange(S)), 0.2)
        # and with flat weights they agree
        w1 = 1.0 / self.p
        a = sample_chain(self.p, w1, 100000, self.rng, 0)
        b = sample_chain(self.p, w1, 100000, self.rng, S - 1)
        pa = np.bincount(a, minlength=S) / len(a)
        pb = np.bincount(b, minlength=S) / len(b)
        self.assertLess(vt.weighted_ks(pa, pb, np.arange(S)), 0.2)

    def test_weights_roundtrip(self):
        import tempfile
        w = {(0, 0): 1.0, (1, 0): 2.5, (0, 1): 3.0, (1, 1): 4.0}
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "w.txt")
            vt.write_weights(f, w)
            self.assertEqual(vt.read_weights(f, 2), w)
            lines = [l.split() for l in open(f)]
            self.assertEqual(lines[1][:2], ["1", "0"])   # first OP fastest


if __name__ == "__main__":
    unittest.main()
