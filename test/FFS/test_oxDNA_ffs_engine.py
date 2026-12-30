#!/usr/bin/env python3
"""Tests of the oxDNA engine of oxDNA_ffs (in-process FFS_MD backend) against the oxDNA binary itself.

    OXDNA_BIN=<build>/bin/oxDNA OXDNA_FFS_BIN=<build>/bin/oxDNA_ffs python3 test_oxDNA_ffs_engine.py

System: the RNA2 8-bp duplex of test/RNA/FFS_MD_RNA2 (16 nucleotides, ~1e5 steps per second). The reference is a run of the
oxDNA binary with sim_type = FFS_MD, the same seed and the same stop condition; the final configurations must agree to
rounding (the two codes execute the same arithmetic, so differences stay at 1e-12 for thousands of steps). Negative controls:
a wrong condition, an unsupported interaction, an unreachable interface and a start configuration outside A must be caught.
"""
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = os.environ.get("OXDNA_FFS_BIN") or os.path.join(ROOT, "build", "bin", "oxDNA_ffs")
OXDNA = os.environ.get("OXDNA_BIN") or os.path.join(ROOT, "build", "bin", "oxDNA")
SRC = os.path.join(ROOT, "test", "RNA", "FFS_MD_RNA2")

MODEL = """interaction_type = RNA2
salt_concentration = 0.5
use_average_seq = true
seq_dep_file = {seq}
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
T = 85C
dt = 0.005
verlet_skin = 0.05
topology = dsrna8.top
"""


def model():
    return MODEL.format(seq=os.path.join(ROOT, "rna_sequence_dependent_parameters.txt"))


def read_conf(path):
    rows = []
    with open(path) as f:
        lines = f.read().splitlines()
    box = [float(x) for x in lines[1].split()[2:5]]
    steps = int(lines[0].split("=")[1])
    for l in lines[3:]:
        if l.strip():
            rows.append([float(x) for x in l.split()])
    return steps, box, rows


def max_conf_diff(a, b):
    """largest difference between two configurations; positions are compared modulo the box"""
    sa, box, ra = read_conf(a)
    sb, _, rb = read_conf(b)
    assert len(ra) == len(rb)
    d = 0.0
    for x, y in zip(ra, rb):
        for k in range(3):
            dd = (x[k] - y[k] + box[k] / 2) % box[k] - box[k] / 2
            d = max(d, abs(dd))
        for k in range(3, 15):
            d = max(d, abs(x[k] - y[k]))
    return d


@unittest.skipUnless(os.path.exists(EXE) and os.path.exists(OXDNA), "oxDNA_ffs or oxDNA not found (OXDNA_FFS_BIN, OXDNA_BIN)")
class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="oxffs_eng_")
        for f in ("dsrna8.top", "init.dat", "op.txt"):
            shutil.copy(os.path.join(SRC, f), cls.dir)
        # the reference start configuration with momenta: 2000 steps of the binary
        cls.start = os.path.join(cls.dir, "start.dat")
        cls._binary(0, 2000, "init.dat", 1, "n_bonds < 0", 7, "start.dat")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def _binary(cls, tag, steps, conf, refresh, cond, seed, out):
        with open(os.path.join(cls.dir, "cond%s.txt" % tag), "w") as f:
            f.write("condition1 = {\n%s\n}\n" % cond.replace("&&", "\n"))
        txt = model() + "".join("%s = %s\n" % kv for kv in [
            ("sim_type", "FFS_MD"), ("backend", "CPU"), ("steps", steps), ("conf_file", conf), ("lastconf_file", out), ("seed", seed),
            ("refresh_vel", refresh), ("restart_step_counter", 1), ("order_parameters_file", "op.txt"),
            ("ffs_file", "cond%s.txt" % tag), ("trajectory_file", "/dev/null"), ("energy_file", "/dev/null"),
            ("print_conf_interval", "1e18"), ("print_energy_every", "1e18"), ("no_stdout_energy", 1), ("time_scale", "linear")])
        with open(os.path.join(cls.dir, "ref_input"), "w") as f:
            f.write(txt)
        p = subprocess.run([OXDNA, "ref_input"], cwd=cls.dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.returncode == 0, p.stdout[-2000:]
        return p.stdout

    def _tool(self, *args, extra="", mode="inproc", check=True, name="ffs"):
        txt = model() + """conf_file = init.dat
order_parameters_file = op.txt
ffs_engine = oxdna
ffs_engine_mode = %s
ffs_workdir = %s_work
ffs_seed = 1
ffs_replicas = 1
ffs_walkers = 1
ffs_workers = 1
ffs_flux_cycles = 3
ffs_flux_warmup_steps = 100
ffs_flux_leg_steps = 2000
ffs_flux_max_total_steps = 20000
ffs_stage_trials = 5,5
ffs_cond_A = n_bonds <= 2
ffs_cond_L0 = n_bonds <= 5
ffs_cond_L1 = n_bonds <= 4
%s
""" % (mode, name, extra)
        with open(os.path.join(self.dir, "%s.in" % name), "w") as f:
            f.write(txt)
        p = subprocess.run([EXE, "%s.in" % name] + list(args), cwd=self.dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        if check and p.returncode != 0:
            raise AssertionError(p.stdout[-2000:])
        return p

    def _trial(self, steps, seed, conf, refresh, stops="", mode="inproc", repeat=1, conds="", out="tool_out.dat"):
        p = self._tool("trial", "ffs_trial_steps=%d" % steps, "ffs_trial_seed=%d" % seed, "ffs_trial_conf=%s" % conf,
                       "ffs_trial_refresh=%d" % refresh, "ffs_trial_stops=%s" % stops, "ffs_trial_repeat=%d" % repeat,
                       "ffs_trial_out=%s" % out, extra=conds, mode=mode)
        m = re.search(r"trial: event=(\S+) steps=(\d+)", p.stdout)
        self.assertIsNotNone(m, p.stdout[-1000:])
        return m.group(1), int(m.group(2))

    def test_same_trajectory_as_the_oxdna_binary_inproc_and_fork(self):
        self._binary("a", 3000, "init.dat", 1, "n_bonds < 0", 123, "ref_a.dat")
        for mode in ("inproc", "fork"):
            ev, steps = self._trial(3000, 123, "init.dat", 1, mode=mode)
            self.assertEqual((ev, steps), ("none", 3000))
            self.assertLess(max_conf_diff(os.path.join(self.dir, "ref_a.dat"), os.path.join(self.dir, "tool_out.dat")), 1e-8, mode)

    def test_continuing_run_without_refresh_matches_binary(self):
        self._binary("b", 3000, "start.dat", 0, "n_bonds < 0", 5, "ref_b.dat")
        ev, steps = self._trial(3000, 5, "start.dat", 0)
        self.assertLess(max_conf_diff(os.path.join(self.dir, "ref_b.dat"), os.path.join(self.dir, "tool_out.dat")), 1e-8)

    def test_stop_condition_fires_at_the_same_step_as_in_the_binary(self):
        # AND of two expressions, evaluated after every step; an OR alternative that never holds must not change anything
        out = self._binary("c", 200000, "init.dat", 1, "n_bonds <= 6 && n_bonds >= 1", 3, "ref_c.dat")
        m = re.search(r"Reached condition1", out)
        self.assertIsNotNone(m, "the binary run did not stop: choose another seed or temperature")
        t_ref = read_conf(os.path.join(self.dir, "ref_c.dat"))[0]
        self.assertLess(t_ref, 200000)
        ev, steps = self._trial(200000, 3, "init.dat", 1, stops="X", conds="ffs_cond_X = n_bonds <= 6 && n_bonds >= 1 || n_bonds < 0")
        self.assertEqual((ev, steps), ("X", t_ref))
        self.assertLess(max_conf_diff(os.path.join(self.dir, "ref_c.dat"), os.path.join(self.dir, "tool_out.dat")), 1e-8)

    def test_a_trial_is_a_function_of_state_and_seed_only(self):
        # runs with seeds 11, 12, 13 in one process: the last one must equal a run of seed 13 in a fresh process (the engine
        # clears the cached second Gaussian of Utils::gaussian and reseeds drand48)
        self._trial(1000, 11, "init.dat", 1, repeat=3, out="rep.dat")
        self._trial(1000, 13, "init.dat", 1, repeat=1, out="single.dat")
        self.assertLess(max_conf_diff(os.path.join(self.dir, "rep.dat"), os.path.join(self.dir, "single.dat")), 1e-12)

    def test_wrong_condition_names_fail_loudly(self):
        p = self._tool("trial", extra="ffs_cond_X = nope >= 1", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("cannot parse condition 'X'", p.stdout)
        p = self._tool("trial", "ffs_trial_stops=Y", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown stop condition 'Y'", p.stdout)

    def test_unsupported_interaction_is_refused(self):
        p = self._tool("trial", extra="interaction_type = LJ", check=False, name="lj")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("does not support interaction_type", p.stdout)

    def test_unreachable_interface_gives_zero_crossings(self):
        # L0 can never hold: the walker reaches A and then runs out of budget without a crossing
        p = self._tool("flux", "report", extra="ffs_cond_A = n_bonds <= 8\nffs_cond_L0 = n_bonds < 0\nffs_flux_cycles = 3", name="unreach")
        with open(os.path.join(self.dir, "unreach_work", "report.json")) as fh:
            rep = json.load(fh)
        f = rep["replicas"][0]["flux"]
        self.assertEqual(f["n_cross"], 0)
        self.assertAlmostEqual(f["flux_upper95"], 3.0 / f["T_steps"], delta=1e-15)

    def test_flux_start_outside_A_is_refused(self):
        # the duplex starts with all 8 pairs formed; A requires <= 1 pair and the budget is too small to get there
        p = self._tool("flux", extra="ffs_cond_A = n_bonds <= 0\nffs_flux_leg_steps = 50", check=False, name="outside")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("could not reach A", p.stdout)

    def test_flux_and_stages_run_and_restart(self):
        # a short complete run through the oxDNA engine (85 C: the duplex fluctuates between 4 and 8 pairs); running the
        # same command again must change nothing
        extra = ("ffs_cond_A = n_bonds <= 5\nffs_cond_L0 = n_bonds >= 6\nffs_cond_L1 = n_bonds >= 7\nffs_cond_L2 = n_bonds >= 8\n"
                 "ffs_stage_trials = 40,40,40\nffs_flux_cycles = 4\nffs_flux_warmup_steps = 100000\nffs_flux_leg_steps = 1000000\n"
                 "ffs_flux_max_total_steps = 20000000\nffs_stage_max_steps = 200000\nffs_workers = 2")
        self._tool("flux", "stages", "report", extra=extra, name="full")
        d = os.path.join(self.dir, "full_work")
        def counts():
            out = {}
            for f in sorted(os.listdir(d)):
                if f.endswith(".jsonl"):
                    with open(os.path.join(d, f)) as fh:
                        out[f] = sum(1 for _ in fh)
            return out

        n1 = counts()
        self.assertGreaterEqual(len(n1), 2)  # the flux file and stage 0 (a later stage has no file if its pool is empty)
        self._tool("flux", "stages", "report", extra=extra, name="full")
        self.assertEqual(n1, counts())
        with open(os.path.join(d, "report.json")) as fh:
            rep = json.load(fh)
        self.assertEqual(rep["replicas"][0]["flux"]["n_cross"], 4)
        self.assertEqual(rep["pooled"]["stages"][0]["n_trials"], 40)
        # the stored configurations are oxDNA configurations: the oxDNA binary can read them
        stored = sorted(os.listdir(os.path.join(d, "store", "rep0")))
        self.assertTrue(any(f.startswith("flux_w0_cross") for f in stored))
        self.assertEqual(read_conf(os.path.join(d, "store", "rep0", [f for f in stored if f.startswith("flux_w0_cross")][0]))[1], [20.0, 20.0, 20.0])

    def test_stage_trials_keep_velocities_by_default(self):
        extra = ("ffs_cond_A = n_bonds <= 5\nffs_cond_L0 = n_bonds >= 6\nffs_cond_L1 = n_bonds >= 7\n"
                 "ffs_stage_trials = 20\nffs_flux_cycles = 4\nffs_flux_warmup_steps = 100000\nffs_flux_leg_steps = 1000000\n"
                 "ffs_flux_max_total_steps = 20000000\nffs_stage_max_steps = 200000")

        def trials(name, more):
            self._tool("flux", "stages", extra=extra + more, name=name)
            with open(os.path.join(self.dir, name + "_work", "stage_r0_s0.jsonl")) as fh:
                return sorted((r["t"], r["c"], r["outcome"], r["steps"]) for r in map(json.loads, fh))

        default = trials("veldef", "")
        self.assertEqual(default, trials("velkeep", "\nffs_refresh_velocities = 0"))
        self.assertNotEqual(default, trials("velnew", "\nffs_refresh_velocities = 1"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
