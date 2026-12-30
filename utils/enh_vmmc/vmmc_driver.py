#!/usr/bin/env python3
"""Restartable chunked driver for native VMMC umbrella runs (lane VMMCUMB).

campaign.json
{
  "oxdna": "/path/to/oxDNA",           # CPU build, no MPI needed
  "workdir": ".",                       # run directories are created under <workdir>/runs/<name>
  "workers": 8,                         # concurrent processes (all niced to 19)
  "chunk_steps": 2000000,
  "print_every": 500,                   # energy.dat (internal OP state + weight) every this many steps
  "check_every": 5000,                  # from-scratch order_parameters series (consistency check)
  "base": {key: value, ...},            # oxDNA input keys common to all runs (interaction, box, ...)
  "files": {"topology": path, "op_file": path, ...},   # copied into every run directory, key -> source
  "runs": [ {"name":..., "T": "72C", "seed": 11, "start": path, "weights": path, "side": "assoc",
             "nsteps": 40000000, "equil_steps": 2000000, "extra": {key: value}} ]
}
A run is a sequence of chunks c000, c001, ...; chunk k starts from chunk k-1's last_conf.dat.  A chunk is
complete when its directory holds the file `done`.  Re-running the driver resumes at the first missing chunk.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def write_input(path, kv):
    with open(path, "w") as f:
        for k, v in kv.items():
            if isinstance(v, str) and v.startswith("{"):
                f.write("%s = %s\n" % (k, v))
            else:
                f.write("%s = %s\n" % (k, v))


def chunk_input(camp, run, k, rundir):
    kv = dict(camp.get("base", {}))
    kv.update(dict(
        backend="CPU", sim_type="VMMC", ensemble="NVT",
        T=run["T"], seed=int(run["seed"]) * 1000 + k,
        steps=int(camp["chunk_steps"]),
        umbrella_sampling=1, op_file="../op.txt", weights_file="../weights.txt",
        topology="../" + os.path.basename(camp["files"]["topology"]),
        conf_file="../start.conf" if k == 0 else "../c%03d/last_conf.dat" % (k - 1),
        lastconf_file="last_conf.dat", trajectory_file="trajectory.dat",
        print_conf_interval=int(camp.get("print_conf_interval", 500000)),
        print_energy_every=int(camp.get("print_every", 500)),
        energy_file="energy.dat", no_stdout_energy=1, restart_step_counter=1,
        last_hist_file="last_hist.dat", print_traj_hist_file="false",
        equilibration_steps=int(run.get("equil_steps", 0)) if k == 0 else 0,
        time_scale="linear",
    ))
    kv.update(run.get("extra", {}))
    for key, rel in camp.get("files", {}).items():
        if key in ("topology", "op_file", "weights_file"):
            continue
        kv[key] = "../" + os.path.basename(rel)
    out = "{\nname = op_series.dat\nprint_every = %d\ncol_1 = {\ntype = order_parameters\nop_file = ../op.txt\n}\n}" % int(camp.get("check_every", 5000))
    kv["data_output_1"] = out
    return kv


def setup_run(camp, run):
    wd = os.path.abspath(camp.get("workdir", "."))
    rundir = os.path.join(wd, "runs", run["name"])
    os.makedirs(rundir, exist_ok=True)
    for key, src in camp["files"].items():
        if key == "op_file":
            dst = "op.txt"
        elif key == "weights_file":
            continue
        else:
            dst = os.path.basename(src)
        if not os.path.exists(os.path.join(rundir, dst)):
            shutil.copy(os.path.join(wd, src) if not os.path.isabs(src) else src, os.path.join(rundir, dst))
    if not os.path.exists(os.path.join(rundir, "start.conf")):
        s = run["start"]
        shutil.copy(os.path.join(wd, s) if not os.path.isabs(s) else s, os.path.join(rundir, "start.conf"))
    if not os.path.exists(os.path.join(rundir, "weights.txt")):
        s = run["weights"]
        shutil.copy(os.path.join(wd, s) if not os.path.isabs(s) else s, os.path.join(rundir, "weights.txt"))
    json.dump(run, open(os.path.join(rundir, "run.json"), "w"), indent=1)
    return rundir


def run_one(camp, run):
    rundir = setup_run(camp, run)
    nchunks = (int(run["nsteps"]) + int(camp["chunk_steps"]) - 1) // int(camp["chunk_steps"])
    for k in range(nchunks):
        cdir = os.path.join(rundir, "c%03d" % k)
        if os.path.exists(os.path.join(cdir, "done")):
            continue
        if os.path.exists(cdir):
            shutil.rmtree(cdir)
        os.makedirs(cdir)
        write_input(os.path.join(cdir, "input"), chunk_input(camp, run, k, rundir))
        with open(os.path.join(cdir, "stdout.log"), "w") as lg:
            rc = subprocess.call(["nice", "-n", "19", camp["oxdna"], "input"], cwd=cdir, stdout=lg, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.exists(os.path.join(cdir, "last_hist.dat")) and os.path.exists(os.path.join(cdir, "last_conf.dat"))
        if not ok:
            with open(os.path.join(cdir, "FAILED"), "w") as f:
                f.write("rc=%d\n" % rc)
            return run["name"], False
        with open(os.path.join(cdir, "done"), "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    return run["name"], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    a = ap.parse_args()
    camp = json.load(open(a.campaign))
    os.chdir(os.path.dirname(os.path.abspath(a.campaign)))
    workers = int(camp.get("workers", 4))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, camp, r) for r in camp["runs"]]
        for f in as_completed(futs):
            name, ok = f.result()
            print("%s %s  (%.0f s)" % (name, "OK" if ok else "FAILED", time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
