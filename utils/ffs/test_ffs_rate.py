"""Restart flux versus continuing flux on the exact toy, and the step-resolved reference counter of bf_cross.py."""
import math
import shutil
import tempfile
import unittest

import numpy as np

import bf_cross as bf
import ffs_core as fc
from toy_chain import ToyChain

LEVELS = (11, 13, 15, 17, 20)


def toy(xA):
    return ToyChain(barrier=7.0, coupling=3.0, p_y=0.02, xA=xA, levels=LEVELS)


class TestRestartVersusContinuing(unittest.TestCase):
    def test_exact_continuing_rate_is_the_physical_rate_for_both_A(self):
        # a B hit rewinds the walker to the A state that started the cycle; next to the barrier (xA = 10) that state still has a
        # small chance to reach B again, a bias of the order of that committor (+0.7 % here)
        for xA, tol in ((10, 1e-2), (5, 2e-3)):
            t = toy(xA)
            self.assertAlmostEqual(t.exact_ffs()["rate"] / t.k_qsd(), 1.0, delta=tol)

    def test_exact_restart_rate_with_adjacent_A_is_not_the_rate(self):
        t = toy(10)  # A = {x <= 10} is the complement of L0 = {x >= 11}
        ratio = t.exact_ffs()["rate"] / t.exact_restart_ffs(5)["rate"]
        print("adjacent A: continuing / restart rate = %.3g" % ratio)
        self.assertGreater(ratio, 1.4)  # 1.53: a 1D nearest-neighbour walk re-crosses only a few times
        # with A deep in the well (where the restarts begin) the two schemes agree
        d = toy(5)
        self.assertAlmostEqual(d.exact_ffs()["rate"] / d.exact_restart_ffs(5)["rate"], 1.0, delta=0.05)

    def test_restart_flux_driver_matches_exact_mfpt(self):
        t = toy(10)
        d = tempfile.mkdtemp(prefix="ffs_restart_")
        try:
            lad = fc.Ladder(len(LEVELS))
            wr = [fc.run_flux_restart(t, lad, [5, 0], 0, w, 300, d, 3, 10 ** 6, 10 ** 9) for w in range(4)]
            times = np.array([r["t_f"] for w in wr for r in w if r.get("type") == "cycle"], float)
            flux, exact = 1 / times.mean(), t.exact_restart_ffs(5)["flux"]
            rse = times.std(ddof=1) / times.mean() / math.sqrt(len(times))
            print("restart flux %.4g exact %.4g rel se %.3f" % (flux, exact, rse))
            self.assertLess(abs(flux / exact - 1), 4 * rse)
            # and it is far from the continuing flux of the same interfaces
            self.assertGreater(t.exact_ffs()["flux"] / flux, 1.4)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def naive(d, a_band, warmup, stride):
    """step-by-step version of bf_cross.count_walker for one segment."""
    n, armed, hit = [0, 0, 0, 0], False, [True] * 4
    levels = (8.0, 5.0, 3.0, 2.0)
    for t in range(0, len(d), stride):
        x, count = d[t], t >= warmup
        if bf.band_of(x) >= a_band:
            armed, hit = True, [True] * 4
            continue
        if x <= 8 and armed:
            armed, hit = False, [True, False, False, False]
            n[0] += count
        for i in (1, 2, 3):
            if not hit[i] and x <= levels[i]:
                hit[i] = True
                n[i] += count
    return n


class TestReferenceCounter(unittest.TestCase):
    def test_counter_equals_step_by_step_and_is_segment_independent(self):
        rng = np.random.default_rng(5)
        x = 9 + np.cumsum(rng.normal(0, 0.4, 40000))
        x = np.abs((x - 1) % 36 - 18) + 1  # reflected random walk in [1, 19]
        b = bf.band_of(x)

        def seg(lo, hi):
            part = b[lo:hi + 1]
            ch = np.nonzero(np.diff(part, prepend=-1))[0]
            return (ch, part[ch], hi - lo, False)
        for a_band in (4, 6):
            for stride in (1, 10):
                for warm in (0, 5000):
                    want = naive(x[:-1], a_band, warm, stride)
                    one = bf.count_walker([seg(0, 40000 - 1)], a_band, warm, stride)[0]
                    split = bf.count_walker([seg(0, 7001), seg(7001, 23003), seg(23003, 39999)], a_band, warm, stride)[0]
                    self.assertEqual(one, want)
                    self.assertEqual(split, want)
        self.assertGreater(want[3], 5)

    def test_bonded_segment_restores_the_labels(self):
        # armed in A, segment 1 goes down to d = 1 and ends with a bond; after the rewind the same descent counts again
        s0 = (np.array([0]), np.array([8], np.int8), 10, False)
        down = (np.array([0, 3]), np.array([8, 0], np.int8), 10, True)
        n, T, bonds = bf.count_walker([s0, down, down], 4)
        self.assertEqual((n, T, bonds), ([2, 2, 2, 2], 30, 2))



class TestReferenceResume(unittest.TestCase):
    def test_walker_resumes_from_an_absolute_configuration_path(self):
        import argparse
        import os
        d = tempfile.mkdtemp(prefix="bf_resume_")
        cwd, real, seen = os.getcwd(), bf.run_segment, []

        def fake(a, base, conf, seed, steps, refresh, pair):
            seen.append(conf)
            assert os.path.isabs(conf) and os.path.exists(conf), conf
            return np.array([0]), np.array([8], np.int8), steps + 1, steps, False, "t = %d\n" % steps
        try:
            os.chdir(d)
            open("input", "w").write("T = 25C\n")
            open("start.dat", "w").write("t = 0\n")
            bf.run_segment = fake
            a = argparse.Namespace(out="rel_out", input="input", start="start.dat", steps="20", chunk="10", seed=1, pair=(0, 1))
            bf.walker(a, 0)
            self.assertEqual(len(seen), 2)
            self.assertTrue(seen[1].endswith("conf.dat"))
        finally:
            bf.run_segment = real
            os.chdir(cwd)
            shutil.rmtree(d, ignore_errors=True)


class TestVelocityOption(unittest.TestCase):
    def test_run_stage_passes_the_velocity_choice_to_the_engine(self):
        seen = []

        class Spy(ToyChain):
            def run(self, state, stops, seed, max_steps, refresh_velocities=True, tag=""):
                seen.append(refresh_velocities)
                return super().run(state, stops, seed, max_steps, refresh_velocities, tag)
        t = Spy(barrier=7.0, coupling=3.0, p_y=0.02, xA=10, levels=LEVELS)
        d = tempfile.mkdtemp(prefix="ffs_vel_")
        try:
            fc.run_stage(t, fc.Ladder(len(LEVELS)), 0, [[11, 0]], 5, 2, d, 1)
            self.assertEqual(set(seen), {False})  # the default keeps the velocities
            for flag, rep in ((True, 0), (False, 1)):
                seen.clear()
                fc.run_stage(t, fc.Ladder(len(LEVELS)), 0, [[11, 0]], 5, rep, d, 1, refresh_velocities=flag)
                self.assertEqual(set(seen), {flag})
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
