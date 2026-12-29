"""Null calibration of the gates: false-reject rates of the plan-literal and the proposed calibrated thresholds on
stationary, correct toy runs (window exchange on the double well, per-move kernel, correct swap rule).

    python -m enh_diag.calibration out.json [n_cells] [n_blocks]

Each cell has 4 sets (2 folded-side starts, 2 unfolded-side starts) and 13 windows.  Results are MEASURED on toy data
only; they say how often a gate rejects a correct run, not how well it detects a wrong one (see tests)."""
from __future__ import annotations

import json
import sys

import numpy as np

from . import assess, toy
from .committor import ts_slice_test
from .gates import CALIBRATED_THRESHOLDS

CENTERS = np.arange(-1.5, 1.501, 0.25)
KAPPA = 30.0
EDGES = np.arange(-2.0, 2.0001, 0.1)


def toy_cell(seed0, n_blocks=3000, steps=30, v0=6.0):
    well = toy.DoubleWell(v0=v0)
    sets = []
    s = seed0
    for side, x0 in (("folded", 1.0), ("unfolded", -1.0)):
        for rep in range(2):
            s += 1
            log, _ = toy.window_exchange(well, CENTERS, KAPPA, n_blocks, steps, seed=s, x0=x0)
            sets.append(assess.UmbrellaSet("%s%d" % (side, rep + 1), side, s, log))
    rng = np.random.default_rng(seed0)
    x = rng.uniform(-0.15, 0.15, 200)
    k = rng.binomial(100, well.committor_ab(x, -0.9, 0.9))
    return assess.UmbrellaCell(sets=sets, bias_u=toy.harmonic_u(CENTERS, KAPPA), edges=EDGES, q_fold=0.0,
                               q_fold_from_structure=True, lo=-0.9, hi=0.9, dg_offsets=(-0.2, 0.0, 0.2),
                               committor=ts_slice_test(k, 100),
                               controls=dict(known_answer_reproduced=True, wrong_rule_detected=True))


def run(n_cells=8, n_blocks=3000, n_boot=40):
    tally = {name: {g: 0 for g in ["E%d" % i for i in range(1, 10)] + ["all"]} for name in ("plan_literal", "calibrated")}
    n_sets = 0
    for c in range(n_cells):
        cell = toy_cell(1000 * (c + 1), n_blocks)
        for name, th in (("plan_literal", None), ("calibrated", CALIBRATED_THRESHOLDS)):
            out = assess.assess_cell(cell, n_boot=n_boot, thresholds=th)
            for s in out["sets"].values():
                v = s["verdict"]
                for g in ["E%d" % i for i in range(1, 10)]:
                    tally[name][g] += bool(v[g]["passed"])
                tally[name]["all"] += bool(v["summary"]["all_pass"])
                if name == "plan_literal":
                    n_sets += 1
    n_sets_each = n_sets
    return dict(n_cells=n_cells, n_sets=n_sets_each, n_blocks=n_blocks,
                pass_rate={name: {g: v / n_sets_each for g, v in t.items()} for name, t in tally.items()})


if __name__ == "__main__":
    n_cells = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    res = run(n_cells, n_blocks)
    open(sys.argv[1], "w").write(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
