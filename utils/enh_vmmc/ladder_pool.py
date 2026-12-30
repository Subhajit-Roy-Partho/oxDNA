#!/usr/bin/env python3
"""Frame pool by a ladder of driven windows (lane VMMCUMB, A1 pre-production; replaces funnel pilots).

For a 1-D ordered state list: pass 'up' starts at the first state (start conf given), and for each rung
(a -> b) runs with weights {a: 1, b: R} (0 elsewhere), R increased until the final state is b; the final
configuration is stored as the pool frame of state b (and the previous frame stays as the frame of a).
Pass 'down' does the same from the last state.  Both passes give frames in every state from both sides.

usage: ladder_pool.py campaign.json spec.json
spec: {"name": "T72", "T": "72C", "states": [0,...,8], "steps": 200000,
       "up_start": "start_dissoc.conf", "down_start": "start_assoc.conf", "R": [1e2, 1e4, 1e6, 1e8]}
Output: pools/<name>/up/f<idx>_s<state>.conf and pools/<name>/down/... (nop = 1)
"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vmmc_driver as drv
import vmmc_tools as vt


def main():
    camp = json.load(open(sys.argv[1])); spec = json.load(open(sys.argv[2]))
    base = os.path.dirname(os.path.abspath(sys.argv[1])); os.chdir(base)
    states = list(spec["states"])
    from concurrent.futures import ThreadPoolExecutor

    def walk(side, order, start):
        outd = os.path.join("pools", spec["name"], side); os.makedirs(outd, exist_ok=True)
        cur = start
        # frame for the first state: the start conf itself (state checked by the first rung)
        first = os.path.join(outd, "f0000_start.conf")
        shutil.copy(start, first)
        relabel = [first]
        for k in range(len(order) - 1):
            a, b = order[k], order[k + 1]
            ok = False
            for ri, R in enumerate(spec.get("R", [1e2, 1e4, 1e6, 1e8])):
                wf = os.path.join("pools", spec["name"], "%s_w%d_%d_R%g.txt" % (side, a, b, R))
                vt.write_weights(wf, {(s,): (1.0 if s == a else (R if s == b else 0.0)) for s in states})
                c = dict(camp); c["workdir"] = base; nst = int(spec.get("steps_by_rung", {}).get("%d_%d" % (a, b), spec["steps"]))
                c["chunk_steps"] = nst; c["print_every"] = 500
                r = dict(name="pool/%s/%s_%d_%d_try%d" % (spec["name"], side, a, b, ri), T=spec["T"], seed=11 * (k + 1) + ri + (0 if side == "up" else 500),
                         start=cur, weights=wf, side=side, nsteps=nst, equil_steps=0)
                c["runs"] = [r]
                name, good = drv.run_one(c, r)
                assert good, name
                cd = os.path.join("runs", r["name"], "c000")
                e = vt.read_energy(os.path.join(cd, "energy.dat"), 1)
                final = int(e["states"][-1, 0])
                if relabel:       # the state of the start frame is what the run reports at step 0 (not assumed)
                    s0 = int(e["states"][0, 0])
                    os.rename(relabel[0], os.path.join(outd, "f0000_s%d.conf" % s0))
                    relabel.clear()
                if final == b:
                    nxt = os.path.join(outd, "f%04d_s%d.conf" % (k + 1, b))
                    shutil.copy(os.path.join(cd, "last_conf.dat"), nxt)
                    cur = nxt
                    ok = True
                    print(side, "rung", a, "->", b, "R=%g" % R, flush=True)
                    break
            if not ok:
                raise SystemExit("ladder %s stuck at rung %d->%d" % (side, a, b))

    only = spec.get("only")
    with ThreadPoolExecutor(max_workers=2) as ex:
        fs = []
        if only in (None, "up"):
            fs.append(ex.submit(walk, "up", states, spec["up_start"]))
        if only in (None, "down"):
            fs.append(ex.submit(walk, "down", states[::-1], spec["down_start"]))
        for f in fs:
            f.result()


if __name__ == "__main__":
    main()
