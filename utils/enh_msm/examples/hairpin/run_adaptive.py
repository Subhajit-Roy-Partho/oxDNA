#!/usr/bin/env python3
"""Adaptive-sampling campaign for the DNA hairpin MSM (runs on the host that has the oxDNA binary).

  run_adaptive.py seed  --base B --pool pool.json            # shared seed round (round 0 of every arm)
  run_adaptive.py arm   --base B --arm least_counts --rounds 9   # resumable: state in B/<arm>/state.pkl

All numbers (budget, lags, clusters, strategies) come from PROTOCOL_msm.md; nothing is tuned here.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # .../utils
sys.path.insert(0, str(HERE))
import enh_msm as E  # noqa: E402
from enh_msm.adaptive import RunResult  # noqa: E402
from enh_msm.oxdna_io import FrameRef, read_frame  # noqa: E402
from hairpin_features import N_NUC, make_feature_fn  # noqa: E402


def runner_for(a, workdir):
    native = read_frame(Path(a.base) / "native.conf", N_NUC, 0).pos
    tpl = (HERE / "template_md.in").read_text()
    return E.OxDNARunner(a.binary, tpl, workdir, make_feature_fn(native), steps=a.steps,
                         files=[HERE / "initial.top", HERE / "op_stem.txt"],
                         extra={"TEMP": f"{a.temp}K", "PRINT": a.print_every},
                         n_workers=a.workers, nice=19)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seed", "arm"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--binary", default="<REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA")
    ap.add_argument("--pool")
    ap.add_argument("--arm", default="least_counts")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--print-every", type=int, default=2500)
    ap.add_argument("--temp", type=int, default=340)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--clusters", type=int, default=100)
    ap.add_argument("--lag", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args()
    base = Path(a.base)

    if a.cmd == "seed":
        pool = [FrameRef(p["path"], p["index"], N_NUC) for p in json.load(open(a.pool))]
        runner = runner_for(a, base / "seed")
        out = base / "seed_round.pkl"
        if out.exists():
            print("seed round exists:", out)
            return
        res = runner.run(pool, [1000 + i for i in range(len(pool))], 0)
        for r, s in zip(res, pool):
            r.meta["start_ref"] = s
        pickle.dump(res, open(out, "wb"))
        print("seed round done:", len(res), "runs,", sum(len(r.features) for r in res), "frames")
        return

    seed_res = pickle.load(open(base / "seed_round.pkl", "rb"))
    arm_dir = base / a.arm
    arm_dir.mkdir(exist_ok=True)
    runner = runner_for(a, arm_dir)
    arm_seed = a.seed + 17 * sorted(E.adaptive.STRATEGIES).index(a.arm)
    drv = E.AdaptiveDriver(runner, a.clusters, a.lag, strategy=a.arm, runs_per_round=a.runs, seed=arm_seed,
                           initial_refs=[r.meta["start_ref"] for r in seed_res], dt=a.print_every, refit_every=1)
    state = arm_dir / "state.pkl"
    if state.exists():
        s = pickle.load(open(state, "rb"))
        drv.results, drv.history, drv.rng, drv._seed_counter, drv.round_id = s["results"], s["history"], s["rng"], s["seed_counter"], s["round_id"]
        drv.frames_total, drv.steps_total, drv.wall_total, drv.disc = s["frames"], s["steps"], s["wall"], s["disc"]
        print("resumed at round", drv.round_id)
    else:
        drv.add(seed_res)

    def save(d, r):
        s = dict(results=d.results, history=d.history, rng=d.rng, seed_counter=d._seed_counter, round_id=d.round_id + 1,
                 frames=d.frames_total, steps=d.steps_total, wall=d.wall_total, disc=d.disc)
        pickle.dump(s, open(str(state) + ".tmp", "wb"))
        Path(str(state) + ".tmp").replace(state)
        print(f"[{a.arm}] round {r}: runs {len(d.results)} frames {d.frames_total} wall(sum) {d.wall_total:.0f}s", flush=True)

    drv.callback = save
    while drv.round_id < a.rounds:
        drv.step()


if __name__ == "__main__":
    main()
