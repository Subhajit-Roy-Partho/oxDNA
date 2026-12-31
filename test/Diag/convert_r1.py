#!/usr/bin/env python3
"""Convert the R1 earlier-run umbrella logs (umbrella_log.jsonl) to the text exchange-log format read by oxDNA_diag and write
one input file per cell.  Usage: convert_r1.py R1_work_dir out_dir

Exchange-log format: '# parity_start = 0' then one line per block: block x_0 .. x_{K-1} a_0 .. a_{K-1}."""
import json, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
r1 = json.loads((src / "umbrella_folding_20261227.json").read_text())["sets"]
for cell in ("1KIS_stock", "1KIS_v11", "1L2X_v11"):
    logs, sides, seeds = [], [], []
    for lab, side in (("native1", "folded"), ("native2", "folded"), ("unfolded1", "unfolded"), ("unfolded2", "unfolded")):
        d = src / "umb" / ("%s_%s" % (cell, lab))
        man = json.loads((d / "manifest.json").read_text())
        fn = out / ("%s_%s.log" % (cell, lab))
        with open(fn, "w") as f:
            f.write("# parity_start = 0\n")
            for line in open(d / "umbrella_log.jsonl"):
                e = json.loads(line)
                f.write("%d %s %s\n" % (e["block"], " ".join("%d" % q for q in e["q"]), " ".join("%d" % a for a in e["assign"])))
        logs.append(str(fn)); sides.append(side); seeds.append(str(man["seed"]))
    centers = [w["center"] for w in man["windows"]]
    kappas = sorted({w["kappa"] for w in man["windows"]})
    assert len(kappas) == 1
    qf = r1["%s_native1" % cell]["q_fold"]
    with open(out / ("%s.in" % cell), "w") as f:
        f.write("task = umbrella\n")
        f.write("exchange_logs = %s\n" % ", ".join(logs))
        f.write("exchange_sides = %s\n" % ", ".join(sides))
        f.write("exchange_labels = native1, native2, unfolded1, unfolded2\n")
        f.write("exchange_seeds = %s\n" % ", ".join(seeds))
        f.write("bias_centers = %s\n" % ", ".join("%g" % c for c in centers))
        f.write("bias_kappa = %g\n" % kappas[0])
        f.write("bin_lo = -0.5\nbin_hi = %g\nbin_width = 1\n" % (man["n_reference_pairs"] + 0.5))
        f.write("q_fold = %g\nq_fold_from_structure = false\nstate_lo = 2\nstate_hi = %g\n" % (qf, qf))
        f.write("bootstrap_draws = 200\nbootstrap_seed = 0\n")
