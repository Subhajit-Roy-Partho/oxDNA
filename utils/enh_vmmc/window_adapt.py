#!/usr/bin/env python3
"""Window-based pre-production weights (lane VMMCUMB, rule A1: data discarded).

Windows are sets of order-parameter states (hard walls: weight 0 outside).  Inside each window the weights are
flattened iteratively; start frames come from frame pools made by pool_pilot.py (both sides).  The final global
flat weights are w = 1 / p_hat, with p_hat from WHAM over ALL window runs (every run has its own constant weight
file, which WHAM handles).

usage: window_adapt.py campaign.json spec.json
spec: {"name": "T72", "T": "72C", "nop": 1, "states": [[0],[1],...,[8]],
       "windows": [[[0],[1]], [[1],[2]], ...], "pools": ["pools/T72/up", "pools/T72/down"],
       "iters": 5, "steps": 200000, "per_pool": 2, "seed": 7, "workers": 12, "eta": 0.8,
       "out": "weights_T72.txt", "global_floor": 1e-12}
"""
import glob, json, os, re, sys, random
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vmmc_driver as drv
import vmmc_tools as vt


def frames_in(pool, window):
    ws = set(tuple(s) for s in window)
    out = []
    for f in sorted(glob.glob(os.path.join(pool, "f*_s*.conf"))):
        m = re.search(r"_s([0-9_]+)\.conf$", f)
        s = tuple(int(x) for x in m.group(1).split("_"))
        if s in ws:
            out.append(f)
    return out


def main():
    camp = json.load(open(sys.argv[1])); spec = json.load(open(sys.argv[2]))
    base = os.path.dirname(os.path.abspath(sys.argv[1])); os.chdir(base)
    nop = int(spec.get("nop", 1))
    states = [tuple(s) for s in spec["states"]]
    space = vt.StateSpace(states); S = len(space)
    rng = random.Random(int(spec.get("seed", 7)))
    eta = float(spec.get("eta", 0.8))
    windows = [[tuple(s) for s in w] for w in spec["windows"]]
    wwin = [{s: 1.0 for s in w} for w in windows]
    # window weights files: all states listed, 0 outside the window
    all_counts, all_w = [], []
    log = []
    for it in range(int(spec["iters"])):
        runs, meta = [], []
        for wi, w in enumerate(windows):
            wf = os.path.join("adapt", spec["name"], "win%02d_it%02d.txt" % (wi, it))
            os.makedirs(os.path.dirname(wf), exist_ok=True)
            full = {s: (wwin[wi].get(s, 0.0)) for s in states}
            vt.write_weights(wf, full)
            for pi, pool in enumerate(spec["pools"]):
                cand = frames_in(pool, w)
                if not cand:
                    continue
                for k in range(int(spec.get("per_pool", 2))):
                    runs.append(dict(name="adapt/%s/w%02d_it%02d_p%d_k%d" % (spec["name"], wi, it, pi, k), T=spec["T"],
                                     seed=1000 * it + 10 * wi + 3 * pi + k + 1, start=rng.choice(cand), weights=wf,
                                     side="pool%d" % pi, nsteps=int(spec["steps"]), equil_steps=0))
                    meta.append((wi, full))
        acamp = dict(camp); acamp["workdir"] = base; acamp["chunk_steps"] = int(spec["steps"])
        acamp["print_every"] = int(spec.get("print_every", 200)); acamp["runs"] = runs
        wk = int(spec.get("workers", 8))
        with ThreadPoolExecutor(max_workers=wk) as ex:
            res = list(ex.map(lambda r: drv.run_one(acamp, r), runs))
        bad = [n for n, ok in res if not ok]
        if bad:
            raise SystemExit("failed runs: %s" % bad[:5])
        per_win = [np.zeros(S) for _ in windows]
        for r, (wi, full) in zip(runs, meta):
            e = vt.read_energy(os.path.join("runs", r["name"], "c000", "energy.dat"), nop)
            ids = space.ids(e["states"]); n0 = len(ids) // 10
            c = np.bincount(ids[n0:], minlength=S).astype(float)
            per_win[wi] += c
            all_counts.append(c); all_w.append(np.array([full[s] for s in states]))
        msg = []
        for wi, w in enumerate(windows):
            n = np.array([per_win[wi][space.id[s]] for s in w])
            nm = (n + 0.5).mean()
            for s, ns in zip(w, n):
                wwin[wi][s] = wwin[wi][s] * ((ns + 0.5) / nm) ** (-eta)
            m = min(wwin[wi].values())
            wwin[wi] = {s: v / m for s, v in wwin[wi].items()}
            msg.append("w%d:%s" % (wi, "/".join("%d" % x for x in n)))
        print("iter %d: %s" % (it, " ".join(msg)), flush=True)
        log.append(msg)
    counts = np.array(all_counts); wmat = np.array(all_w)
    p, Z = vt.wham_discrete(counts, wmat)
    pmax = p.max()
    wf = {}
    for i, s in enumerate(states):
        wf[s] = 1.0 / max(p[i], float(spec.get("global_floor", 1e-12)) * pmax)
    m = min(wf.values()); wf = {s: v / m for s, v in wf.items()}
    vt.write_weights(spec["out"], wf, header="global flat weights from window_adapt.py (%s), pre-production" % spec["name"])
    json.dump(dict(p_hat={str(s): float(p[i]) for i, s in enumerate(states)}, counts_total=counts.sum(0).tolist(), log=log),
              open(spec["out"] + ".adapt.json", "w"), indent=1)
    print("p_hat:", " ".join("%s:%.3g" % (s[0] if nop == 1 else s, p[i]) for i, s in enumerate(states)))
    print("wrote", spec["out"])


if __name__ == "__main__":
    main()
