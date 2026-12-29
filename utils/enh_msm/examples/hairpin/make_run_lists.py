#!/usr/bin/env python3
"""Write the run lists and C++ input files for the hairpin campaign analysis (oxDNA_msm, mode analyse).

  make_run_lists.py --base prod340 --direct direct_T340 --out analysis_cpp [--binary ...]
Run lists: <out>/<arm>.runs (seed runs + all rounds in state.pkl), <out>/direct.runs (segments of the direct runs).
"""
import argparse
import glob
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import enh_msm  # noqa: E402,F401  (needed to unpickle RunResult / FrameRef)

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--direct", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-round", type=int, default=None, help="use only runs of rounds <= this (history snapshots)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(exist_ok=True)
base = Path(a.base).resolve()
for arm in ("least_counts", "uniform_states", "population", "initial"):
    sp = base / arm / "state.pkl"
    if not sp.exists():
        continue
    st = pickle.load(open(sp, "rb"))
    dirs = [r.meta["dir"] for r in st["results"] if a.max_round is None or r.meta.get("round", -1) <= a.max_round]
    (out / f"{arm}.runs").write_text("\n".join(dirs) + "\n")
    print(arm, len(dirs), "runs")
lines = []
for rd in sorted(glob.glob(f"{a.direct}/*/")):
    name = Path(rd.rstrip("/")).name
    group = "folded" if name.startswith("F") else "unfolded"
    segs = sorted(glob.glob(f"{rd}seg*/"), key=lambda p: int(Path(p.rstrip("/")).name[3:]))
    for s in segs:
        if (Path(s) / "done").exists():
            lines.append(f"{s.rstrip('/')} {group} {name}")
(out / "direct.runs").write_text("\n".join(lines) + "\n")
print("direct segments", len(lines))
