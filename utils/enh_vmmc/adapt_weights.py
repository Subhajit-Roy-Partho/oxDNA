#!/usr/bin/env python3
"""Flat-histogram adaptation of VMMC umbrella weights (lane VMMCUMB).  PRE-PRODUCTION only: the data of
these runs are never used for the reported free energies (protocol rule A1 in PROTOCOL_vmmc.md).

usage: adapt_weights.py campaign.json adapt_spec.json
adapt_spec.json: {"name": "T72", "T": "72C", "iters": 8, "steps": 400000, "seeds": [1,2],
                  "starts": {"assoc": path, "dissoc": path}, "weights0": path, "out": "weights_T72.txt",
                  "nop": 1, "eta": 0.7, "workers": 8, "extra": {...}}
Each iteration launches len(starts)*len(seeds) runs of `steps` steps from the SAME start list with the current
weights, counts the visited states from energy.dat (internal OP state), and updates
    log w <- log w - eta * log( (n_s + 0.5) / mean_over_allowed(n + 0.5) )
Final weights: w = 1 / p_hat with p_hat the pooled WHAM estimate over all iterations (p_hat floored at 1e-4
of its maximum), states never visited keep 3x their last weight.  Zero weights (hard walls) are kept at 0.
"""
import json
import os
import sys
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vmmc_driver as drv
import vmmc_tools as vt


def main():
    camp = json.load(open(sys.argv[1]))
    spec = json.load(open(sys.argv[2]))
    base = os.path.dirname(os.path.abspath(sys.argv[1]))
    os.chdir(base)
    nop = int(spec.get("nop", 1))
    eta = float(spec.get("eta", 0.7))
    w = vt.read_weights(spec["weights0"], nop)
    states = sorted(w, key=lambda s: tuple(reversed(s)))
    space = vt.StateSpace(states)
    S = len(space)
    allowed = np.array([w[s] > 0 for s in states])
    hist = []       # (counts (R,S), wvec (R,S)) across iterations
    log = []
    workers = int(spec.get("workers", camp.get("workers", 4)))
    for it in range(int(spec["iters"])):
        wf = os.path.join("adapt", spec["name"], "w_it%02d.txt" % it)
        os.makedirs(os.path.dirname(wf), exist_ok=True)
        vt.write_weights(wf, w)
        acamp = dict(camp)
        acamp["workdir"] = base
        acamp["chunk_steps"] = int(spec["steps"])
        acamp["print_every"] = int(spec.get("print_every", 200))
        runs = []
        for side, st in spec["starts"].items():
            for sd in spec["seeds"]:
                runs.append(dict(name="adapt/%s/it%02d_%s_s%d" % (spec["name"], it, side, sd), T=spec["T"],
                                 seed=int(sd) + 100 * it, start=st, weights=wf, side=side,
                                 nsteps=int(spec["steps"]), equil_steps=0, extra=spec.get("extra", {})))
        acamp["runs"] = runs
        acamp["workers"] = workers
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(lambda r: drv.run_one(acamp, r), runs))
        if not all(ok for _, ok in res):
            raise SystemExit("adaptation run failed: %s" % res)
        counts = np.zeros((len(runs), S))
        for ri, r in enumerate(runs):
            e = vt.read_energy(os.path.join("runs", r["name"], "c000", "energy.dat"), nop)
            ids = space.ids(e["states"])
            n0 = len(ids) // 10
            counts[ri] = np.bincount(ids[n0:], minlength=S)
        wmat = np.array([[w[s] for s in states]] * len(runs))
        hist.append((counts, wmat))
        n = counts.sum(0)
        nm = (n[allowed] + 0.5).mean()
        flat = n[allowed].min() / max(n[allowed].max(), 1)
        log.append(dict(iter=it, min_over_max=float(flat), visited=int((n[allowed] > 0).sum()), allowed=int(allowed.sum()),
                        counts=n.astype(int).tolist()))
        print("iter %d: visited %d/%d, min/max counts %.3g" % (it, (n[allowed] > 0).sum(), allowed.sum(), flat), flush=True)
        for i, s in enumerate(states):
            if w[s] > 0:
                w[s] = w[s] * ((n[i] + 0.5) / nm) ** (-eta)
        m = min(v for v in w.values() if v > 0)
        w = {s: (v / m if v > 0 else 0.0) for s, v in w.items()}
    # pooled WHAM over all iterations
    counts = np.concatenate([h[0] for h in hist])
    wmat = np.concatenate([h[1] for h in hist])
    p, Z = vt.wham_discrete(counts, wmat)
    pmax = p.max()
    wf_final = {}
    for i, s in enumerate(states):
        if not allowed[i]:
            wf_final[s] = 0.0
        elif counts[:, i].sum() == 0:
            wf_final[s] = w[s] * 3.0
        else:
            wf_final[s] = 1.0 / max(p[i], 1e-4 * pmax)
    m = min(v for v in wf_final.values() if v > 0)
    wf_final = {s: (v / m if v > 0 else 0.0) for s, v in wf_final.items()}
    vt.write_weights(spec["out"], wf_final, header="flat-histogram weights from adapt_weights.py (%s), pre-production" % spec["name"])
    json.dump(dict(log=log, p_hat={str(s): float(p[i]) for i, s in enumerate(states)}),
              open(spec["out"] + ".adapt.json", "w"), indent=1)
    print("wrote", spec["out"])


if __name__ == "__main__":
    main()
