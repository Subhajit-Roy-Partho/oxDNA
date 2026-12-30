#!/usr/bin/env python3
"""Frame pools from funnel pilots (lane VMMCUMB, pre-production rule A1).

usage: pool_pilot.py campaign.json pool_spec.json
pool_spec: {"name": "B1_T72", "T": "72C", "nop": 1, "steps": 2000000, "frame_every": 5000,
            "pilots": {"up": {"start": "start_dissoc.conf", "weights": "w_up.txt", "seed": 1},
                       "down": {"start": "start_assoc.conf", "weights": "w_down.txt", "seed": 2}}}
Runs each pilot as one chunk (trajectory every frame_every steps, energy every frame_every steps so that the
OP state of every frame is known), then writes pools/<name>/<pilot>_f<k>_s<state>.conf for every frame.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vmmc_driver as drv
import vmmc_tools as vt
import confio


def main():
    camp = json.load(open(sys.argv[1])); spec = json.load(open(sys.argv[2]))
    base = os.path.dirname(os.path.abspath(sys.argv[1])); os.chdir(base)
    nop = int(spec.get("nop", 1))
    c = dict(camp); c["workdir"] = base; c["chunk_steps"] = int(spec["steps"])
    c["print_every"] = int(spec["frame_every"]); c["print_conf_interval"] = int(spec["frame_every"])
    runs = []
    for side, p in spec["pilots"].items():
        runs.append(dict(name="pool/%s/%s" % (spec["name"], side), T=spec["T"], seed=int(p["seed"]), start=p["start"],
                         weights=p["weights"], side=side, nsteps=int(spec["steps"]), equil_steps=0))
    c["runs"] = runs; c["workers"] = len(runs)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(runs)) as ex:
        res = list(ex.map(lambda r: drv.run_one(c, r), runs))
    assert all(ok for _, ok in res), res
    N = None
    for r in runs:
        cd = os.path.join("runs", r["name"], "c000")
        e = vt.read_energy(os.path.join(cd, "energy.dat"), nop)
        # N from the topology header
        top = os.path.join("runs", r["name"], os.path.basename(camp["files"]["topology"]))
        N = confio.read_top(top)[0]
        outd = os.path.join("pools", spec["name"], r["side"]); os.makedirs(outd, exist_ok=True)
        cnt = {}
        for k, fr in confio.iter_frames(os.path.join(cd, "trajectory.dat"), N):
            if k >= len(e["states"]):
                break
            s = tuple(int(v) for v in e["states"][k])
            confio.write_conf(os.path.join(outd, "f%04d_s%s.conf" % (k, "_".join(map(str, s)))), fr)
            cnt[s] = cnt.get(s, 0) + 1
        print(r["side"], "frames per state:", dict(sorted(cnt.items())))


if __name__ == "__main__":
    main()
