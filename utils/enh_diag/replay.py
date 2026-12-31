"""Replay of the R1 earlier-run umbrella data (12 sets, MC2 engine, block-filter design) through the gate evaluator.

The data are NOT part of the repository: default location <REVIEWS>/R1_umbrella/work
(override with the environment variable ENH_DIAG_R1_DIR).  Log format per line: {"block", "assign", "q"}.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .assess import UmbrellaCell, UmbrellaSet, assess_cell
from .exchange import ExchangeLog

DEFAULT_DIR = "<REVIEWS>/R1_umbrella/work"


def r1_dir():
    return Path(os.environ.get("ENH_DIAG_R1_DIR", DEFAULT_DIR))


def available():
    d = r1_dir()
    return (d / "umbrella_folding_20261227.json").exists() and (d / "umb").is_dir()


def load_set(name):
    d = r1_dir() / "umb" / name
    man = json.loads((d / "manifest.json").read_text())
    lines = [json.loads(l) for l in (d / "umbrella_log.jsonl").read_text().splitlines() if l.strip()]
    q = np.array([e["q"] for e in lines], dtype=float)
    assign = np.array([e["assign"] for e in lines], dtype=int)
    centers = [w["center"] for w in man["windows"]]
    kappas = [w["kappa"] for w in man["windows"]]
    return ExchangeLog(q, assign, parity_start=0), dict(centers=centers, kappas=kappas, n_ref=int(man["n_reference_pairs"]),
                                                       seed=man.get("seed"), start=man.get("start"))


def r1_json():
    return json.loads((r1_dir() / "umbrella_folding_20261227.json").read_text())


def make_cell(cell_name, lo=2.0):
    """cell_name: '1KIS_stock' | '1KIS_v11' | '1L2X_v11'.  q_fold as run by R1 (5th percentile of native-start Q, so NOT
    defined from the structure: attestation False); round-trip boundaries lo = 2 (R1) and hi = q_fold."""
    js = r1_json()["sets"]
    sets = []
    meta = None
    for lab, side in (("native1", "folded"), ("native2", "folded"), ("unfolded1", "unfolded"), ("unfolded2", "unfolded")):
        log, m = load_set("%s_%s" % (cell_name, lab))
        sets.append(UmbrellaSet(lab, side, m["seed"], log))
        meta = m
    q_fold = js["%s_native1" % cell_name]["q_fold"]
    c, k = np.array(meta["centers"]), np.array(meta["kappas"])
    edges = np.arange(-0.5, meta["n_ref"] + 1.0, 1.0)

    def u(w, x):
        return 0.5 * k[w] * (np.asarray(x, float) - c[w]) ** 2
    return UmbrellaCell(sets=sets, bias_u=u, edges=edges, q_fold=float(q_fold), q_fold_from_structure=False, lo=lo, hi=float(q_fold))


CELLS = ("1KIS_stock", "1KIS_v11", "1L2X_v11")


def replay(n_boot=200, cells=CELLS, thresholds=None):
    return {c: assess_cell(make_cell(c), n_boot=n_boot, thresholds=thresholds) for c in cells}


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else (None if np.isnan(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Replay the R1 umbrella data through the gate evaluator")
    ap.add_argument("out")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--calibrated", action="store_true", help="use gates.CALIBRATED_THRESHOLDS instead of the plan values")
    a = ap.parse_args(argv)
    from .gates import CALIBRATED_THRESHOLDS
    res = replay(n_boot=a.n_boot, thresholds=CALIBRATED_THRESHOLDS if a.calibrated else None)
    for cell in res.values():
        for s in cell["sets"].values():
            s["details"].pop("p", None)
    Path(a.out).write_text(json.dumps(to_jsonable(res), indent=1))


if __name__ == "__main__":
    main()
