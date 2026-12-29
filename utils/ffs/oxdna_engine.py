"""ffs_core engine that runs the oxDNA binary with sim_type = FFS_MD (CPU).

Every ``run`` starts one oxDNA process from a configuration file and stops at the first step at which one of the requested
stop conditions (written to an ``ffs_file``) holds. A condition is a list of alternatives (OR); an alternative is a list of
expressions (AND) in the syntax of the FFS_MD backend, ``<order parameter name> <op> <value>`` with op in ``< <= > >= ==``,
e.g. ``[["d1 <= 2.0"], ["nb >= 1"]]`` means ``d1 <= 2.0 OR nb >= 1``. The order parameters (``bond`` and ``mindistance``) are
defined in the ``order_parameters_file`` of the oxDNA input.

Configuration files with velocities are the state. States returned by ``run`` are temporary files in ``scratch``; ``persist``
copies one into ``store`` and returns its path relative to ``store`` (portable between machines); ``release`` removes a
temporary state.
"""
import os
import re
import shutil
import subprocess
import tempfile
import time

from ffs_core import Engine, RunResult

OVERRIDDEN = {"sim_type", "steps", "conf_file", "lastconf_file", "seed", "refresh_vel", "restart_step_counter",
              "order_parameters_file", "ffs_file", "trajectory_file", "energy_file", "print_conf_interval",
              "print_energy_every", "no_stdout_energy", "log_file", "backend", "external_forces_file"}


def read_input(path):
    """Parse an oxDNA input file into an ordered dict (no support for nested { } blocks, which FFS runs do not need)."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class OxDNAEngine(Engine):
    def __init__(self, executable, base_input, order_parameters_file, conditions, scratch, store, extra=None):
        """base_input: dict (or path of an input file) with the model keys (interaction_type, T, dt, thermostat, topology,
        salt_concentration, ...). Relative file names in it are resolved against the current directory NOW."""
        self.exe = os.path.abspath(executable)
        if isinstance(base_input, str):
            base_input = read_input(base_input)
        self.base = dict(base_input)
        for k in ("topology", "seq_dep_file"):
            if k in self.base:
                self.base[k] = os.path.abspath(self.base[k])
        self.base.setdefault("time_scale", "linear")
        if "interaction_type" not in self.base:
            raise ValueError("base input must set interaction_type explicitly")
        self.op_file = os.path.abspath(order_parameters_file)
        self.conditions = {k: [list(a) for a in v] for k, v in conditions.items()}
        self.scratch = os.path.abspath(scratch)
        self.store = os.path.abspath(store)
        os.makedirs(self.scratch, exist_ok=True)
        os.makedirs(self.store, exist_ok=True)
        self.extra = dict(extra or {})
        self.n_runs = 0

    # ---- paths ----
    def _resolve(self, state):
        if os.path.isabs(state):
            return state
        return os.path.join(self.store, state)

    def _ephemeral(self, state):
        return os.path.isabs(state) and os.path.commonpath([os.path.abspath(state), self.scratch]) == self.scratch

    def persist(self, state, key):
        src = self._resolve(state)
        rel = key + ".dat"
        dst = os.path.join(self.store, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp%d" % os.getpid()
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        return rel

    def release(self, state):
        if isinstance(state, str) and self._ephemeral(state):
            try:
                os.remove(state)
            except OSError:
                pass

    # ---- running ----
    def _write_conditions(self, path, stops):
        order = []
        lines = []
        n = 0
        for name in stops:
            if name not in self.conditions:
                raise KeyError("unknown stop condition %r (known: %s)" % (name, sorted(self.conditions)))
            for alt in self.conditions[name]:
                n += 1
                order.append(name)
                lines.append("condition%d = {\n%s\n}\n" % (n, "\n".join(alt)))
        with open(path, "w") as f:
            f.write("".join(lines))
        return order

    def _input(self, d, conf, seed, steps, refresh, extra):
        inp = {k: v for k, v in self.base.items() if k not in OVERRIDDEN}
        inp.update({"sim_type": "FFS_MD", "backend": "CPU", "steps": "%d" % steps, "conf_file": conf,
                    "lastconf_file": os.path.join(d, "last.dat"), "seed": "%d" % seed,
                    "refresh_vel": "1" if refresh else "0", "restart_step_counter": "1",
                    "order_parameters_file": self.op_file, "ffs_file": os.path.join(d, "cond.txt"),
                    "trajectory_file": "/dev/null", "energy_file": "/dev/null", "print_conf_interval": "1e18",
                    "print_energy_every": "1e18", "no_stdout_energy": "1"})
        inp.update(self.extra)
        inp.update(extra or {})
        path = os.path.join(d, "input")
        with open(path, "w") as f:
            for k, v in inp.items():
                f.write("%s = %s\n" % (k, v))
        return path

    def run(self, state, stops, seed, max_steps, refresh_velocities=True, tag="", extra_input=None, keep_dir=None):
        t0 = time.time()
        conf = self._resolve(state)
        if not os.path.exists(conf):
            raise FileNotFoundError("configuration %s not found" % conf)
        d = tempfile.mkdtemp(prefix="run_", dir=self.scratch)
        try:
            if stops:
                order = self._write_conditions(os.path.join(d, "cond.txt"), stops)
            else:
                order = []
                # a condition that can never hold: the run goes through max_steps
                with open(os.path.join(d, "cond.txt"), "w") as f:
                    f.write("condition1 = {\n%s\n}\n" % self._never())
            inp = self._input(d, conf, seed, int(max_steps), refresh_velocities, extra_input)
            p = subprocess.run([self.exe, inp], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.n_runs += 1
            out = p.stdout
            if p.returncode != 0:
                raise RuntimeError("oxDNA failed (rc=%d) in %s:\n%s" % (p.returncode, d, out[-2000:]))
            last = os.path.join(d, "last.dat")
            with open(last) as f:
                m = re.match(r"\s*t\s*=\s*([0-9.eE+-]+)", f.readline())
            steps = int(round(float(m.group(1)))) if m else 0
            ev = None
            m = re.search(r"Reached condition(\d+)", out)
            if m and order:
                ev = order[int(m.group(1)) - 1]
            elif "Reached stop conditions" in out and not order:
                raise RuntimeError("stop condition fired in a run without stop conditions")
            keep = os.path.join(self.scratch, "st_%s_%d.dat" % (os.path.basename(d), steps))
            shutil.move(last, keep)
            if keep_dir:
                shutil.copy(os.path.join(d, "cond.txt"), keep_dir)
            return RunResult(ev, steps, keep, time.time() - t0)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def _never(self):
        # distance parameters are always >= 0, so 'x < 0' never holds; use the first order parameter of the op file
        with open(self.op_file) as f:
            txt = f.read()
        names = re.findall(r"name\s*=\s*(\S+)", txt)
        types = re.findall(r"order_parameter\s*=\s*(\S+)", txt)
        for n, t in zip(names, types):
            if t == "mindistance":
                return "%s < 0" % n
        return "%s < 0" % names[0]

    def trace(self, state, stops, seed, max_steps, print_every, refresh_velocities=True):
        """Like run, but also returns the order-parameter columns printed every ``print_every`` steps:
        (RunResult, rows) with rows = list of lists [step, U, P, K, op values ...]. In the FFS_MD backend the hydrogen-bond
        parameters come first (in file order), then the distance parameters."""
        t0 = time.time()
        conf = self._resolve(state)
        d = tempfile.mkdtemp(prefix="trace_", dir=self.scratch)
        try:
            order = self._write_conditions(os.path.join(d, "cond.txt"), stops)
            ef = os.path.join(d, "energy.dat")
            inp = self._input(d, conf, seed, int(max_steps), refresh_velocities,
                              {"energy_file": ef, "print_energy_every": "%d" % print_every})
            p = subprocess.run([self.exe, inp], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if p.returncode != 0:
                raise RuntimeError("oxDNA failed (rc=%d):\n%s" % (p.returncode, p.stdout[-2000:]))
            with open(os.path.join(d, "last.dat")) as f:
                steps = int(round(float(re.match(r"\s*t\s*=\s*([0-9.eE+-]+)", f.readline()).group(1))))
            m = re.search(r"Reached condition(\d+)", p.stdout)
            ev = order[int(m.group(1)) - 1] if m else None
            rows = []
            with open(ef) as f:
                for line in f:
                    if line.strip() and not line.startswith("#"):
                        rows.append([float(x) for x in line.split()])
            keep = os.path.join(self.scratch, "st_%s_%d.dat" % (os.path.basename(d), steps))
            shutil.move(os.path.join(d, "last.dat"), keep)
            return RunResult(ev, steps, keep, time.time() - t0), rows
        finally:
            shutil.rmtree(d, ignore_errors=True)
