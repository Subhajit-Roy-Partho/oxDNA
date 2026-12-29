"""Tests of ffs_core against the exact lattice toy, with negative controls.

Run from this directory:  python3 -m pytest -q test_ffs.py     (or: python3 test_ffs.py)
The oxDNA engine tests need the environment variable OXDNA_BIN (an oxDNA binary built from this branch)."""
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffs_core as fc  # noqa: E402
from toy_chain import ToyChain  # noqa: E402


def run_ffs_toy(toy, workdir, reps=3, walkers=4, cycles_per_walker=150, trials=(2500, 2500, 2500, 2500), seed0=11,
                back_target=None, nthreads=4):
    ladder = fc.Ladder(len(toy.levels))
    res = {"flux": [], "stages": [], "pools": []}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(nthreads) as ex:
        for rep in range(reps):
            futs = [ex.submit(fc.run_flux_walker, toy, ladder, [toy.xA - 2, 0], rep, w, cycles_per_walker, workdir, seed0,
                              2000, 10 ** 6, 10 ** 8, back_target) for w in range(walkers)]
            wr = [f.result() for f in futs]
            res["flux"].append(fc.flux_estimate(wr))
            pool = fc.flux_pool(wr)
            stg = []
            pools = [pool]
            for i in range(ladder.n_stages):
                tr = fc.run_stage(toy, ladder, i, pool, trials[i], rep, workdir, seed0, nthreads=nthreads)
                stg.append(fc.stage_estimate(tr, len(pool), seed=rep))
                pool = fc.stage_pool(tr)
                pools.append(pool)
                if not pool:
                    break
            res["stages"].append(stg)
            res["pools"].append(pools)
    return ladder, res


class TestToyExact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.02)
        cls.exact = cls.toy.exact_ffs()
        cls.dir = tempfile.mkdtemp(prefix="ffs_toy_")
        cls.ladder, cls.res = run_ffs_toy(cls.toy, cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_exact_ffs_construction_equals_physical_rate(self):
        # independent check of the exact solver and of the FFS formula itself (quasi-stationary decay rate of the chain)
        self.assertAlmostEqual(self.exact["rate"] / self.toy.k_qsd(), 1.0, delta=2e-3)

    def test_flux_matches_exact(self):
        N = sum(f["n_cross"] for f in self.res["flux"])
        T = sum(f["T_steps"] for f in self.res["flux"])
        flux = N / T
        # error from the independent replicas
        fl = np.array([f["flux"] for f in self.res["flux"]])
        se = fl.std(ddof=1) / math.sqrt(len(fl))
        print("flux %.4g +- %.2g exact %.4g (renewal se %.2g)" % (flux, se, self.exact["flux"], self.res["flux"][0]["se_renewal"]))
        self.assertLess(abs(flux - self.exact["flux"]), 4 * se + 0.02 * self.exact["flux"])
        self.assertLess(se / flux, 0.1)

    def test_stage_probabilities_match_exact(self):
        for i in range(self.ladder.n_stages):
            n = sum(r[i]["n_trials"] for r in self.res["stages"])
            s = sum(r[i]["n_success"] for r in self.res["stages"])
            P = s / n
            se = max(math.sqrt(P * (1 - P) / n), 1e-9)
            seb = np.sqrt(np.mean([r[i]["se_boot"] ** 2 for r in self.res["stages"]]) / len(self.res["stages"]))
            print("stage %d: P=%.4f +- %.4f (boot %.4f) exact %.4f" % (i, P, se, seb, self.exact["P"][i]))
            self.assertLess(abs(P - self.exact["P"][i]), 4 * max(se, seb))

    def test_rate_matches_exact(self):
        rates = []
        for rep in range(len(self.res["flux"])):
            f = self.res["flux"][rep]["flux"]
            Ps = [s["P"] for s in self.res["stages"][rep]]
            rates.append(fc.rate_from_parts(f, Ps)[0])
        comb = fc.combine_replicas(rates)
        print("rate %.4g +- %.2g (geo %.4g) exact %.4g" % (comb["mean"], comb["se"], comb["geo_mean"], self.exact["rate"]))
        self.assertLess(abs(comb["mean"] - self.exact["rate"]), 4 * comb["se"] + 0.03 * self.exact["rate"])

    def test_bootstrap_error_includes_pool_variation(self):
        # the starting configurations are a finite sample of the crossing distribution: when the success probability
        # depends on the configuration, the error of P must contain that spread, the plain binomial error does not
        rng = np.random.default_rng(1)

        def make(p_c):
            trials = []
            for t in range(4000):
                c = int(rng.integers(40))
                trials.append({"t": t, "c": c, "outcome": "success" if rng.random() < p_c[c] else "fail", "steps": 10})
            return fc.stage_estimate(trials, 40)

        het = make(np.where(np.arange(40) % 2 == 0, 0.05, 0.6))
        expected = math.sqrt(0.275 ** 2 / 40 + 0.325 * 0.675 / 4000)
        self.assertAlmostEqual(het["se_boot"] / expected, 1.0, delta=0.25)
        self.assertGreater(het["se_boot"], 3 * het["se_binom"])
        hom = make(np.full(40, 0.3))
        self.assertAlmostEqual(hom["se_boot"] / hom["se_binom"], 1.0, delta=0.25)


class TestNegativeControls(unittest.TestCase):
    def test_wrong_back_rule_inflates_flux(self):
        toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.02)
        exact = toy.exact_ffs()
        d = tempfile.mkdtemp(prefix="ffs_neg_")
        try:
            ladder = fc.Ladder(len(toy.levels))
            wr = [fc.run_flux_walker(toy, ladder, [toy.xA - 2, 0], 0, w, 80, d, 5, 2000, 10 ** 6, 10 ** 8, "NL0")
                  for w in range(8)]
            f = fc.flux_estimate(wr)
            print("wrong rule flux %.4g (se %.2g) vs exact %.4g" % (f["flux"], f["se_walkers"], exact["flux"]))
            self.assertGreater(f["flux"], exact["flux"] + 4 * f["se_walkers"])
            self.assertGreater(f["flux"], 1.3 * exact["flux"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_unreachable_interface_gives_zero_crossings_and_a_bound(self):
        toy = ToyChain(levels=(40, 41, 42))  # x never reaches these levels
        d = tempfile.mkdtemp(prefix="ffs_zero_")
        try:
            ladder = fc.Ladder(3)
            recs = fc.run_flux_walker(toy, ladder, [toy.xA - 2, 0], 0, 0, 10, d, 3, 1000, 5000, 100000)
            f = fc.flux_estimate([recs])
            self.assertEqual(f["n_cross"], 0)
            self.assertGreater(f["T_steps"], 90000)
            self.assertAlmostEqual(f["flux_upper95"], 3.0 / f["T_steps"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_start_outside_A_is_refused(self):
        toy = ToyChain()
        d = tempfile.mkdtemp(prefix="ffs_start_")
        try:
            ladder = fc.Ladder(len(toy.levels))
            # start in the B well with a tiny leg budget: A is not reached, must not produce a flux
            with self.assertRaises(fc.StallError):
                fc.run_flux_walker(toy, ladder, [25, 0], 0, 0, 5, d, 3, 100, 50, 10 ** 6)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestRestartFlux(unittest.TestCase):
    def test_restart_flux_equals_first_passage_rate(self):
        # restarts from one configuration measure 1 / <first-passage time to L0>; exact value from the chain
        toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.02)
        ladder = fc.Ladder(len(toy.levels))
        mL0 = toy._mask(toy.conds["L0"])
        H, t = toy._absorb(None, [mL0])
        exact_t = t[toy.idx(toy.xA - 2, 0)]
        d = tempfile.mkdtemp(prefix="ffs_rs_")
        try:
            wr = [fc.run_flux_restart(toy, ladder, [toy.xA - 2, 0], 0, w, 150, d, 4, 10 ** 6, 10 ** 8) for w in range(6)]
            f = fc.flux_estimate(wr)
            self.assertAlmostEqual(1.0 / f["flux"] / exact_t, 1.0, delta=4 * f["se_walkers"] / f["flux"] + 0.02)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestRestart(unittest.TestCase):
    def test_flux_and_stage_restart_reproduce_uninterrupted_run(self):
        toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.02)
        ladder = fc.Ladder(len(toy.levels))
        d1, d2 = tempfile.mkdtemp(prefix="ffs_r1_"), tempfile.mkdtemp(prefix="ffs_r2_")
        try:
            full = fc.run_flux_walker(toy, ladder, [6, 0], 0, 0, 12, d1, 9, 1000, 10 ** 6, 10 ** 8)
            fc.run_flux_walker(toy, ladder, [6, 0], 0, 0, 5, d2, 9, 1000, 10 ** 6, 10 ** 8)
            part = fc.run_flux_walker(toy, ladder, [6, 0], 0, 0, 12, d2, 9, 1000, 10 ** 6, 10 ** 8)
            strip = lambda recs: [{k: v for k, v in r.items() if k != "cpu"} for r in recs]
            self.assertEqual(strip(full), strip(part))
            pool = fc.flux_pool([full])
            tr_full = fc.run_stage(toy, ladder, 0, pool, 60, 0, d1, 9)
            fc.run_stage(toy, ladder, 0, pool, 25, 0, d2, 9)
            tr_part = fc.run_stage(toy, ladder, 0, pool, 60, 0, d2, 9)
            key = lambda tr: sorted((r["t"], r["c"], r["outcome"], r["steps"]) for r in tr)
            self.assertEqual(key(tr_full), key(tr_part))
        finally:
            shutil.rmtree(d1, ignore_errors=True)
            shutil.rmtree(d2, ignore_errors=True)


class TestCommittor(unittest.TestCase):
    def _run(self, toy, seed):
        d = tempfile.mkdtemp(prefix="ffs_com_")
        try:
            ladder, res = run_ffs_toy(toy, d, reps=1, walkers=4, cycles_per_walker=60, trials=(1500, 1500, 1500, 1500), seed0=seed)
            pool = res["pools"][0][2]  # configurations at L2 (x = 15, near the top of the barrier)
            shots = fc.run_committor(toy, ladder, pool, 40, 60, d, seed, nthreads=4)
            return fc.committor_analysis(shots, seed=1)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_slow_hidden_variable_is_flagged(self):
        toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.02)
        ex = toy.exact_committor(2)
        self.assertGreater(abs(ex[0] - ex[1]), 0.2)
        out = self._run(toy, 21)
        print("slow y:", out["verdict"], out.get("p_value"), out.get("p_mean"))
        self.assertEqual(out["verdict"], "coordinate not sufficient")

    def test_fast_hidden_variable_is_accepted(self):
        toy = ToyChain(barrier=7.0, coupling=3.0, p_y=0.9)
        ex = toy.exact_committor(2)
        self.assertLess(abs(ex[0] - ex[1]), 0.02)
        out = self._run(toy, 22)
        print("fast y:", out["verdict"], out.get("p_value"), out.get("p_mean"))
        self.assertTrue(out["coordinate_sufficient"])


class TestBruteForceRates(unittest.TestCase):
    def test_labelled_rates_match_exact_chain(self):
        # long unbiased runs of the toy; the barrier is lowered so that both directions occur often
        import bf_rates
        toy = ToyChain(barrier=4.5, coupling=1.0, p_y=0.3)
        exact = toy.exact_ffs()
        # finer observation: record x every 20 steps
        trajs = []
        for s in range(6):
            state = [5, 0]
            x = []
            for chunk in range(4000):
                r = toy.run(state, [], 7000 + s * 10000 + chunk, 20)
                state = r.state
                x.append(state[0])
            trajs.append(x)
        out = bf_rates.summarize(trajs, lambda v: v <= toy.xA, lambda v: v >= toy.levels[-1], 20)
        self.assertGreater(out["n_ab"], 5)
        # K from the equilibrium distribution of the chain with the same labelling (reversible chain: time labelled B / A)
        mA = toy._mask(toy.conds["A"])
        mB = toy._mask(toy.conds["L%d" % (len(toy.levels) - 1)])
        H, _ = toy._absorb(None, [mA, mB])
        pi = toy.pi
        pB_label = float(sum(pi[s] * H[s][mB].sum() for s in range(len(pi))))
        pA_label = float(sum(pi[s] * H[s][mA].sum() for s in range(len(pi))))
        K_exact = pB_label / pA_label
        print("bf K_label %.3g +- %.2g exact %.3g; n_ab %d n_ba %d" % (out["K_label"], out["K_label_se_jack"], K_exact, out["n_ab"], out["n_ba"]))
        self.assertLess(abs(out["K_label"] - K_exact), 4 * out["K_label_se_jack"] + 0.05 * K_exact)
        self.assertAlmostEqual(out["k_ab"] / out["k_ba"], out["K_label"], delta=0.5 * out["K_label"])


@unittest.skipUnless(os.environ.get("OXDNA_BIN"), "OXDNA_BIN not set")
class TestOxDNAEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from oxdna_engine import OxDNAEngine
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(here, "..", "..", "test", "DNA", "DSDNA8")
        cls.dir = tempfile.mkdtemp(prefix="ffs_ox_")
        shutil.copy(os.path.join(src, "dsdna8.top"), cls.dir)
        shutil.copy(os.path.join(src, "init.dat"), cls.dir)
        with open(os.path.join(cls.dir, "op.txt"), "w") as f:
            f.write("{\norder_parameter = bond\nname = nb\n" + "".join("pair%d = %d, %d\n" % (i + 1, i, 15 - i) for i in range(8)) + "}\n")
        base = {"interaction_type": "DNA2", "salt_concentration": "0.5", "T": "20C", "dt": "0.005", "thermostat": "john",
                "newtonian_steps": "103", "diff_coeff": "2.5", "verlet_skin": "0.05", "topology": os.path.join(cls.dir, "dsdna8.top")}
        conds = {"never": [["nb >= 100"]], "always": [["nb >= 0"]], "A": [["nb <= 0"]], "L0": [["nb >= 1"]]}
        cls.eng = OxDNAEngine(os.environ["OXDNA_BIN"], base, os.path.join(cls.dir, "op.txt"), conds,
                              os.path.join(cls.dir, "scratch"), os.path.join(cls.dir, "store"))
        cls.start = os.path.join(cls.dir, "init.dat")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_no_event_runs_to_max_steps(self):
        r = self.eng.run(self.start, ["never"], 1, 2000)
        self.assertIsNone(r.event)
        self.assertEqual(r.steps, 2000)
        self.eng.release(r.state)

    def test_event_names_follow_the_stops_not_the_condition_index(self):
        r = self.eng.run(self.start, ["never", "always"], 1, 2000)
        self.assertEqual(r.event, "always")
        self.assertEqual(r.steps, 1)  # conditions are evaluated after each step, not before the first
        self.eng.release(r.state)
        r = self.eng.run(self.start, ["always", "never"], 1, 2000)
        self.assertEqual(r.event, "always")

    def test_same_seed_same_result_different_seed_differs(self):
        r1 = self.eng.run(self.start, ["never"], 5, 300)
        r2 = self.eng.run(self.start, ["never"], 5, 300)
        r3 = self.eng.run(self.start, ["never"], 6, 300)
        t = lambda r: open(r.state).read()
        self.assertEqual(t(r1), t(r2))
        self.assertNotEqual(t(r1), t(r3))

    def test_persist_roundtrip_and_release(self):
        r = self.eng.run(self.start, ["never"], 1, 100)
        h = self.eng.persist(r.state, "a/b")
        self.eng.release(r.state)
        self.assertFalse(os.path.exists(r.state))
        r2 = self.eng.run(h, ["never"], 1, 10)
        self.assertEqual(r2.steps, 10)
        self.eng.release(h)  # persisted handles are never deleted by release
        self.assertTrue(os.path.exists(os.path.join(self.eng.store, h)))

    def test_unsupported_interaction_fails_loudly(self):
        from oxdna_engine import OxDNAEngine
        base = dict(self.eng.base)
        base["interaction_type"] = "LJ"
        eng = OxDNAEngine(os.environ["OXDNA_BIN"], base, self.eng.op_file, self.eng.conditions,
                          os.path.join(self.dir, "s2"), os.path.join(self.dir, "t2"))
        with self.assertRaises(RuntimeError) as cm:
            eng.run(self.start, ["never"], 1, 100)
        self.assertIn("does not support interaction_type", str(cm.exception))


@unittest.skipUnless(os.environ.get("OXDNA_BIN"), "OXDNA_BIN not set")
class TestRNA2FFS(unittest.TestCase):
    """FFS_MD with RNA2 against the MD backend and against the hb_list observable (RNA2 8-bp duplex of test/RNA/FFS_MD_RNA2).
    The two backends integrate the same trajectory for ~1.6e4 steps, after which rounding errors make them diverge."""

    @classmethod
    def setUpClass(cls):
        here = os.path.dirname(os.path.abspath(__file__))
        cls.root = os.path.abspath(os.path.join(here, "..", ".."))
        cls.src = os.path.join(cls.root, "test", "RNA", "FFS_MD_RNA2")
        cls.dir = tempfile.mkdtemp(prefix="ffs_rna2_")
        for f in ("dsrna8.top", "init.dat", "op.txt", "conditions.txt"):
            shutil.copy(os.path.join(cls.src, f), cls.dir)
        cls.exe = os.environ["OXDNA_BIN"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def _run(self, tag, sim_type, T, steps, every, op="op.txt", hb_list=False, interaction="RNA2"):
        d = os.path.join(self.dir, tag)
        os.makedirs(d, exist_ok=True)
        keys = ["backend = CPU", "sim_type = %s" % sim_type, "steps = %d" % steps, "seed = 11", "thermostat = john",
                "newtonian_steps = 103", "diff_coeff = 2.5", "T = %s" % T, "dt = 0.005", "verlet_skin = 0.05",
                "interaction_type = %s" % interaction, "salt_concentration = 0.5", "use_average_seq = true",
                "seq_dep_file = %s" % os.path.join(self.root, "rna_sequence_dependent_parameters.txt"),
                "topology = ../dsrna8.top", "conf_file = ../init.dat", "trajectory_file = /dev/null",
                "refresh_vel = 1", "restart_step_counter = 1", "energy_file = energy.dat",
                "print_energy_every = %d" % every, "print_conf_interval = 1e12", "no_stdout_energy = 1", "time_scale = linear"]
        if sim_type == "FFS_MD":
            keys += ["order_parameters_file = ../%s" % op, "ffs_file = ../conditions.txt"]
        if hb_list:
            keys += ["data_output_1 = {\n name = hb_list.dat\n print_every = %d\n col_1 = { type = hb_list }\n}" % every]
        with open(os.path.join(d, "input"), "w") as f:
            f.write("\n".join(keys) + "\n")
        import subprocess
        r = subprocess.run([self.exe, "input"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:])
        rows = [[float(x) for x in l.split()] for l in open(os.path.join(d, "energy.dat")) if l.strip()]
        blocks = []
        if hb_list:
            for l in open(os.path.join(d, "hb_list.dat")):
                l = l.strip()
                if l.startswith("# step"):
                    blocks.append([])
                elif l:
                    a, b = [int(x) for x in l.split()[:2]]
                    blocks[-1].append((min(a, b), max(a, b)))
        return rows, blocks, r.stdout

    def test_ffs_md_energy_equals_md_energy(self):
        ffs, _, _ = self._run("e_ffs", "FFS_MD", "20C", 5000, 100)
        md, _, _ = self._run("e_md", "MD", "20C", 5000, 100)
        self.assertEqual(len(ffs), len(md))
        self.assertLess(max(abs(a[1] - b[1]) for a, b in zip(ffs, md)), 2e-6)

    def test_missing_debye_hueckel_would_be_detected(self):
        rna2, _, _ = self._run("d_rna2", "MD", "20C", 15000, 100)
        rna, _, _ = self._run("d_rna", "MD", "20C", 15000, 100, interaction="RNA")
        self.assertGreater(abs(np.mean([r[1] for r in rna2]) - np.mean([r[1] for r in rna])), 5e-3)

    def test_bond_op_equals_hb_list(self):
        every = 20
        ffs, _, _ = self._run("b_ffs", "FFS_MD", "85C", 8000, every)
        md, blocks, _ = self._run("b_md", "MD", "85C", 8000, every, hb_list=True)
        op = {(i, 15 - i) for i in range(8)}
        nb_ffs = [int(r[4]) for r in ffs]
        nb_hb = [len([p for p in b if p in op]) for b in blocks]
        # output 0 is printed before the first step (order parameters are evaluated after a step)
        self.assertEqual(nb_ffs[1:], nb_hb[1:len(nb_ffs)])
        self.assertGreaterEqual(len(set(nb_ffs[1:])), 3, "temperature too low: nb never changed, the comparison proves nothing")

    def test_noncomplementary_pair_is_not_counted_and_warns(self):
        with open(os.path.join(self.dir, "op_bad.txt"), "w") as f:
            f.write("{\norder_parameter = bond\nname = n_bonds\npair1 = 0, 14\npair2 = 1, 15\n}\n")
        rows, _, out = self._run("bad", "FFS_MD", "20C", 3000, 100, op="op_bad.txt")
        self.assertTrue(all(int(r[4]) == 0 for r in rows))
        self.assertIn("not complementary", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
