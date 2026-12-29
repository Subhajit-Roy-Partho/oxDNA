#!/usr/bin/env python3
"""Tests of the oxDNA_ffs executable against the exact lattice toy, with negative controls, and (needs only the binary)
against the oxDNA FFS_MD backend.

    OXDNA_FFS_BIN=<build>/bin/oxDNA_ffs python3 test_oxDNA_ffs.py          (toy tests, ~1 minute on 3 cores)
    OXDNA_BIN=<build>/bin/oxDNA OXDNA_FFS_BIN=... python3 test_oxDNA_ffs.py  (adds the engine tests)

Only the Python standard library is used. The exact values were computed with utils/ffs/toy_chain.py:
    ToyChain(barrier=7.0, coupling=3.0, p_y=0.02).exact_ffs()
(see docs/source/ffs_tool.md). The tests mirror utils/ffs/test_ffs.py, which is the reference oracle.
"""
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = os.environ.get("OXDNA_FFS_BIN") or os.path.join(ROOT, "build", "bin", "oxDNA_ffs")

# ToyChain(barrier=7.0, coupling=3.0, p_y=0.02).exact_ffs() and related exact numbers
EXACT_FLUX = 0.0006758339468374722
EXACT_P = [0.16872586130198172, 0.2942715743162264, 0.5058542177834651, 0.7795422221964186]
EXACT_RATE = 1.3232289291821785e-05
EXACT_FIRST_PASSAGE_L0 = 1524.1059590240593  # mean first-passage time from (xA - 2, 0) to L0 (restart flux)

TOY = """ffs_engine = toy
toy_barrier = 7.0
toy_coupling = 3.0
toy_p_y = {p_y}
ffs_workdir = work
ffs_seed = {seed}
ffs_replicas = {reps}
ffs_walkers = {walkers}
ffs_workers = {workers}
ffs_fsync = 0
ffs_flux_cycles = {cycles}
ffs_flux_warmup_steps = {warmup}
ffs_flux_leg_steps = {leg}
ffs_flux_max_total_steps = {maxtot}
ffs_stage_trials = {trials}
{extra}
"""


def toy_input(reps=3, walkers=4, cycles=150, trials="2500,2500,2500,2500", seed=11, p_y=0.02, warmup=2000, leg=1000000,
              maxtot=100000000, workers=3, extra=""):
    return TOY.format(reps=reps, walkers=walkers, cycles=cycles, trials=trials, seed=seed, p_y=p_y, warmup=warmup, leg=leg,
                      maxtot=maxtot, workers=workers, extra=extra)


def run_tool(d, text, *args, check=True):
    path = os.path.join(d, "input")
    with open(path, "w") as f:
        f.write(text)
    p = subprocess.run([EXE, path] + list(args), cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=3000)
    if check and p.returncode != 0:
        raise AssertionError("oxDNA_ffs failed (rc=%d):\n%s" % (p.returncode, p.stdout[-3000:]))
    return p


def report(d):
    with open(os.path.join(d, "work", "report.json")) as f:
        return json.load(f)


def records(d, name):
    out = []
    with open(os.path.join(d, "work", name)) as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # a torn line (see test_torn_last_line_is_ignored_and_redone)
    return out


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestToyExact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="oxffs_toy_")
        run_tool(cls.dir, toy_input())
        cls.rep = report(cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_flux_matches_exact(self):
        fl = [r["flux"]["flux"] for r in self.rep["replicas"]]
        se = statistics.stdev(fl) / math.sqrt(len(fl))
        flux = self.rep["pooled"]["flux"]
        print("flux %.4g +- %.2g exact %.4g" % (flux, se, EXACT_FLUX))
        self.assertLess(abs(flux - EXACT_FLUX), 4 * se + 0.02 * EXACT_FLUX)
        self.assertLess(se / flux, 0.1)

    def test_stage_probabilities_match_exact(self):
        for i, s in enumerate(self.rep["pooled"]["stages"]):
            se = max(s["se_binom"], s["se_boot"])
            print("stage %d: P=%.4f +- %.4f (boot %.4f) exact %.4f" % (i, s["P"], s["se_binom"], s["se_boot"], EXACT_P[i]))
            self.assertLess(abs(s["P"] - EXACT_P[i]), 4 * se)

    def test_rate_matches_exact(self):
        c = self.rep["combined_replicas"]
        print("rate %.4g +- %.2g (geo %.4g) exact %.4g" % (c["mean"], c["se"], c["geo_mean"], EXACT_RATE))
        self.assertLess(abs(c["mean"] - EXACT_RATE), 4 * c["se"] + 0.03 * EXACT_RATE)

    def test_report_has_cost_and_text(self):
        self.assertGreater(self.rep["final_stage_successes"], 0)
        self.assertGreater(self.rep["cost_steps_per_final_crossing"], 0)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "work", "report.txt")))


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestNegativeControls(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="oxffs_neg_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_wrong_back_rule_inflates_flux(self):
        run_tool(self.dir, toy_input(reps=1, walkers=8, cycles=80, seed=5, extra="ffs_back_target = NL0\nffs_phases = flux,report"),
                 "flux", "report", check=True)
        f = report(self.dir)["replicas"][0]["flux"]
        print("wrong rule flux %.4g (se %.2g) vs exact %.4g" % (f["flux"], f["se_walkers"], EXACT_FLUX))
        self.assertGreater(f["flux"], EXACT_FLUX + 4 * f["se_walkers"])
        self.assertGreater(f["flux"], 1.3 * EXACT_FLUX)

    def test_unreachable_interface_gives_zero_crossings_and_a_bound(self):
        run_tool(self.dir, toy_input(reps=1, walkers=1, cycles=10, seed=3, warmup=1000, leg=5000, maxtot=100000, workers=1,
                                      trials="10,10",
                                      extra="toy_levels = 40,41,42"), "flux", "report")
        f = report(self.dir)["replicas"][0]["flux"]
        self.assertEqual(f["n_cross"], 0)
        self.assertGreater(f["T_steps"], 90000)
        self.assertAlmostEqual(f["flux_upper95"], 3.0 / f["T_steps"], delta=1e-15)

    def test_start_outside_A_is_refused(self):
        p = run_tool(self.dir, toy_input(reps=1, walkers=1, cycles=5, seed=3, warmup=100, leg=50, maxtot=1000000, workers=1,
                                         extra="ffs_toy_start = 25,0"), "flux", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("could not reach A", p.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "work", "flux_r0_w0.jsonl")))

    def test_unknown_condition_and_bad_keys_fail_loudly(self):
        p = run_tool(self.dir, toy_input(extra="ffs_back_target = NOPE"), "flux", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown stop condition", p.stdout)
        p = run_tool(self.dir, toy_input(trials="10,10"), "flux", "stages", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("ffs_stage_trials", p.stdout)


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestRestartFlux(unittest.TestCase):
    def test_restart_flux_equals_first_passage_rate(self):
        d = tempfile.mkdtemp(prefix="oxffs_rs_")
        try:
            run_tool(d, toy_input(reps=1, walkers=6, cycles=150, seed=4, trials="5,5,5,5",
                                  extra="ffs_flux_mode = restart\ntoy_xA = 8"), "flux", "report")
            f = report(d)["replicas"][0]["flux"]
            mean_t = 1.0 / f["flux"]
            rel_se = f["se_walkers"] / f["flux"]
            print("restart flux: mean first passage %.1f exact %.1f (rel se %.3f)" % (mean_t, EXACT_FIRST_PASSAGE_L0, rel_se))
            self.assertLess(abs(mean_t / EXACT_FIRST_PASSAGE_L0 - 1), 4 * rel_se + 0.02)
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestRestart(unittest.TestCase):
    """A run that is stopped and started again must give exactly the records of an uninterrupted run."""

    @staticmethod
    def _strip(recs):
        return [{k: v for k, v in r.items() if k != "cpu"} for r in recs]

    def test_flux_and_stage_restart_reproduce_uninterrupted_run(self):
        d1, d2 = tempfile.mkdtemp(prefix="oxffs_r1_"), tempfile.mkdtemp(prefix="oxffs_r2_")
        try:
            base = dict(reps=1, walkers=2, seed=9, warmup=1000, leg=1000000, trials="60,60,60,60", workers=2)
            run_tool(d1, toy_input(cycles=12, **base), "flux", "stages", "report")
            run_tool(d2, toy_input(cycles=5, **base), "flux")
            # second invocation: more cycles, and stage trials in two goes
            run_tool(d2, toy_input(cycles=12, **base), "flux")
            run_tool(d2, toy_input(cycles=12, **dict(base, trials="25,25,25,25")), "stages")
            run_tool(d2, toy_input(cycles=12, **base), "stages", "report")
            for w in range(2):
                a = self._strip(records(d1, "flux_r0_w%d.jsonl" % w))
                b = self._strip(records(d2, "flux_r0_w%d.jsonl" % w))
                self.assertEqual(a, b)
            # stage 0 only: the pool of a later stage is the set of successes found so far, which legitimately differs when
            # the previous stage was completed in two goes
            key = lambda recs: sorted((r["t"], r["c"], r["outcome"], r["steps"], json.dumps(r["handle"])) for r in recs)
            self.assertEqual(key(records(d1, "stage_r0_s0.jsonl")), key(records(d2, "stage_r0_s0.jsonl")))
            r1, r2 = report(d1), report(d2)
            self.assertEqual(r1["pooled"]["stages"][0]["P"], r2["pooled"]["stages"][0]["P"])
            self.assertEqual(r1["replicas"][0]["flux"]["flux"], r2["replicas"][0]["flux"]["flux"])
        finally:
            shutil.rmtree(d1, ignore_errors=True)
            shutil.rmtree(d2, ignore_errors=True)

    def test_torn_last_line_is_ignored_and_redone(self):
        d = tempfile.mkdtemp(prefix="oxffs_torn_")
        try:
            base = dict(reps=1, walkers=1, seed=9, warmup=1000, leg=1000000, trials="40,40,40,40", workers=1)
            run_tool(d, toy_input(cycles=6, **base), "flux", "stages")
            path = os.path.join(d, "work", "stage_r0_s0.jsonl")
            with open(path) as fh:
                lines = fh.read().splitlines()
            with open(path, "w") as f:
                f.write("\n".join(lines[:-1]) + "\n" + lines[-1][:12])  # last record cut in the middle
            run_tool(d, toy_input(cycles=6, **base), "stages")
            self.assertEqual(len(records(d, "stage_r0_s0.jsonl")), 40)
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestStageRecords(unittest.TestCase):
    def test_duplicate_and_unplanned_trials_are_ignored_in_the_report(self):
        d = tempfile.mkdtemp(prefix="oxffs_dup_")
        try:
            base = dict(reps=1, walkers=2, seed=9, warmup=1000, trials="50,50,50,50", workers=2, cycles=10)
            run_tool(d, toy_input(**base), "flux", "stages", "report")
            ref = report(d)
            path = os.path.join(d, "work", "stage_r0_s0.jsonl")
            first = open(path).readline().strip()
            with open(path, "a") as f:
                f.write(first + "\n")  # a second runner wrote the same trial
                f.write(json.dumps({"t": 999, "c": 0, "outcome": "success", "steps": 1, "cpu": 0.0, "handle": [11, 0]}) + "\n")
            run_tool(d, toy_input(**base), "report")
            rep = report(d)
            self.assertEqual(rep["pooled"]["stages"][0]["n_trials"], 50)
            self.assertEqual(rep["pooled"]["stages"][0]["P"], ref["pooled"]["stages"][0]["P"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(os.path.exists(EXE), "oxDNA_ffs not found (set OXDNA_FFS_BIN)")
class TestCommittor(unittest.TestCase):
    def _run(self, p_y, seed):
        d = tempfile.mkdtemp(prefix="oxffs_com_")
        try:
            run_tool(d, toy_input(reps=1, walkers=4, cycles=60, trials="1500,1500,1500,1500", seed=seed, p_y=p_y,
                                  extra="ffs_committor_interface = 2\nffs_committor_confs = 40\nffs_committor_shots = 60"),
                     "flux", "stages", "committor", "report")
            return report(d)["committor_L2"]
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_slow_hidden_variable_is_flagged(self):
        out = self._run(0.02, 21)
        print("slow y:", out["verdict"], out.get("p_value"), out.get("p_mean"))
        self.assertEqual(out["verdict"], "coordinate not sufficient")

    def test_fast_hidden_variable_is_accepted(self):
        out = self._run(0.9, 22)
        print("fast y:", out["verdict"], out.get("p_value"), out.get("p_mean"))
        self.assertTrue(out["coordinate_sufficient"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
