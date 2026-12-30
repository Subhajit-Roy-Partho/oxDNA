#!/usr/bin/env python3
"""Command-line driver: direct forward flux sampling with oxDNA (sim_type = FFS_MD) and independent replicas.

    run_ffs.py config.toml flux        [--deadline SECONDS]
    run_ffs.py config.toml stages      [--deadline SECONDS]
    run_ffs.py config.toml committor   [--deadline SECONDS]
    run_ffs.py config.toml report

Every phase is restartable (finished trials and flux cycles are in jsonl files under ``workdir``). See README.md in this
directory and the example configuration in examples/FFS_MD_PY.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import ffs_core as fc  # noqa: E402
from oxdna_engine import OxDNAEngine  # noqa: E402

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def load_config(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    base = os.path.dirname(os.path.abspath(path))
    cfg["_dir"] = base
    cfg["workdir"] = os.path.abspath(os.path.join(base, cfg.get("workdir", "ffs_run")))
    return cfg


def build(cfg):
    base = cfg["_dir"]
    e = cfg["engine"]
    pj = lambda p: p if os.path.isabs(p) else os.path.join(base, p)
    conds = {k: v for k, v in e["conditions"].items()}
    names = ["A"] + ["L%d" % i for i in range(len([k for k in conds if k.startswith("L")]))]
    for n in names:
        if n not in conds:
            raise ValueError("engine.conditions must define A and L0..Ln (missing %s)" % n)
    work = cfg["workdir"]
    os.makedirs(work, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(base)  # relative paths of the base input are relative to the config file
    try:
        eng = OxDNAEngine(pj(e["executable"]), pj(e["input"]), pj(e["order_parameters_file"]), conds,
                          os.path.join(cfg.get("scratch", work), "scratch"), os.path.join(work, "store"),
                          extra=e.get("extra_input"))
    finally:
        os.chdir(cwd)
    ladder = fc.Ladder(len(names) - 1)
    return eng, ladder, pj(e["start_conf"])


def _pool_of(work, ladder, rep, i, flux_records=None):
    """Pool of configurations at interface L_i of replica rep (i = 0: flux crossings)."""
    if i == 0:
        return fc.flux_pool(flux_records)
    tr = fc.read_jsonl(os.path.join(work, "stage_r%d_s%d.jsonl" % (rep, i - 1)))
    return fc.stage_pool(tr)


def flux_records(work, rep, walkers):
    return [fc.read_jsonl(os.path.join(work, "flux_r%d_w%d.jsonl" % (rep, w))) for w in range(walkers)]


def phase_flux(cfg, args):
    eng, ladder, start = build(cfg)
    work = cfg["workdir"]
    f = cfg["flux"]
    R, W = int(cfg["replicas"]), int(cfg.get("walkers", 4))
    deadline = time.time() + args.deadline if args.deadline else None
    log = open(os.path.join(work, "ffs.log"), "a", buffering=1)
    logf = lambda m: log.write("%s %s\n" % (time.strftime("%F %T"), m))
    logf("flux phase: %d replicas x %d walkers, %d cycles per walker" % (R, W, f["cycles_per_walker"]))
    seed0 = int(cfg["seed"])
    with ThreadPoolExecutor(int(cfg.get("threads", R * W))) as ex:
        if f.get("mode", "continuing") == "restart":
            futs = [ex.submit(fc.run_flux_restart, eng, ladder, start, r, w, int(f["cycles_per_walker"]), work, seed0,
                              int(float(f["leg_steps"])), int(float(f["max_total_steps"])), logf, deadline)
                    for r in range(R) for w in range(W)]
        else:
            futs = [ex.submit(fc.run_flux_walker, eng, ladder, start, r, w, int(f["cycles_per_walker"]), work, seed0,
                              int(float(f["warmup_steps"])), int(float(f["leg_steps"])), int(float(f["max_total_steps"])),
                              None, logf, deadline) for r in range(R) for w in range(W)]
        for k, fu in enumerate(futs):
            try:
                fu.result()
            except fc.StallError as e:  # a walker whose start configuration did not reach A is dropped, the others go on
                logf("walker %d dropped: %s" % (k, e))
    logf("flux phase done")


def phase_stages(cfg, args):
    eng, ladder, _ = build(cfg)
    work = cfg["workdir"]
    R, W = int(cfg["replicas"]), int(cfg.get("walkers", 4))
    st = cfg["stages"]
    deadline = time.time() + args.deadline if args.deadline else None
    log = open(os.path.join(work, "ffs.log"), "a", buffering=1)
    logf = lambda m: log.write("%s %s\n" % (time.strftime("%F %T"), m))
    seed0 = int(cfg["seed"])
    only = st.get("only_stage")
    with ThreadPoolExecutor(int(cfg.get("threads", R * W))) as ex:
        for i in range(ladder.n_stages):
            if only is not None and i != only:
                continue
            for r in range(R):
                fl = flux_records(work, r, W) if i == 0 else None
                pool = _pool_of(work, ladder, r, i, fl)
                if not pool:
                    logf("stage %d replica %d: empty pool, skipped" % (i, r))
                    continue
                n = int(st["trials"][i])
                logf("stage %d replica %d: pool %d, trials %d" % (i, r, len(pool), n))
                fc.run_stage(eng, ladder, i, pool, n, r, work, seed0, max_steps=int(float(st.get("max_steps", 1e9))),
                             log=logf, deadline=deadline, executor=ex, refresh_velocities=bool(st.get("refresh_velocities", False)))
                if deadline is not None and time.time() > deadline:
                    logf("deadline reached")
                    return
    logf("stages phase done")


def phase_committor(cfg, args):
    eng, ladder, _ = build(cfg)
    work = cfg["workdir"]
    R = int(cfg["replicas"])
    c = cfg["committor"]
    deadline = time.time() + args.deadline if args.deadline else None
    i = int(c["interface"])
    seed0 = int(cfg["seed"])
    with ThreadPoolExecutor(int(cfg.get("threads", 8))) as ex:
        pool = []
        for r in range(R):
            pool += [(r, h) for h in _pool_of(work, ladder, r, i, flux_records(work, r, int(cfg.get("walkers", 4))) if i == 0 else None)]
        handles = [h for _, h in pool]
        fc.run_committor(eng, ladder, handles, int(c["n_confs"]), int(c["n_shots"]), work, seed0,
                         tag="committor_L%d" % i, max_steps=int(float(c.get("max_steps", 1e9))), deadline=deadline, executor=ex)


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return ("%." + str(nd) + "g") % x


def phase_report(cfg, args):
    eng, ladder, _ = build(cfg)
    work = cfg["workdir"]
    R, W = int(cfg["replicas"]), int(cfg.get("walkers", 4))
    rep_out = []
    tot_steps = 0
    tot_cpu = 0.0
    for r in range(R):
        fr = flux_records(work, r, W)
        fe = fc.flux_estimate(fr)
        stages = []
        for i in range(ladder.n_stages):
            tr = fc.stage_trials_planned(fc.read_jsonl(os.path.join(work, "stage_r%d_s%d.jsonl" % (r, i))), int(cfg["stages"]["trials"][i]))
            pool = _pool_of(work, ladder, r, i, fr if i == 0 else None)
            stages.append(fc.stage_estimate(tr, max(len(pool), 1), seed=r) if tr else {"P": float("nan"), "n_trials": 0})
        Ps = [s["P"] for s in stages]
        ses = [s.get("se_boot", float("nan")) for s in stages]
        rate, rate_se = fc.rate_from_parts(fe.get("flux", float("nan")), Ps, fe.get("se_renewal"), ses)
        steps = fe.get("T_steps", 0) + sum(s.get("steps", 0) for s in stages)
        cpu = fe.get("cpu_s", 0.0) + sum(s.get("cpu_s", 0.0) for s in stages)
        tot_steps += steps
        tot_cpu += cpu
        rep_out.append({"replica": r, "flux": fe, "stages": stages, "rate": rate, "rate_se_propagated": rate_se,
                        "steps": steps, "cpu_s": cpu})
    comb = fc.combine_replicas([x["rate"] for x in rep_out])
    # pooled estimate
    pooled = {}
    N = sum(x["flux"].get("n_cross", 0) for x in rep_out)
    T = sum(x["flux"].get("T_steps", 0) for x in rep_out)
    pooled["flux"] = N / T if T else float("nan")
    pooled["stages"] = []
    for i in range(ladder.n_stages):
        n = sum(x["stages"][i].get("n_trials", 0) for x in rep_out)
        s = sum(x["stages"][i].get("n_success", 0) for x in rep_out)
        ses = [x["stages"][i].get("se_boot", float("nan")) for x in rep_out]
        se = math.sqrt(sum(e * e for e in ses if math.isfinite(e))) / R if all(math.isfinite(e) for e in ses) else float("nan")
        pooled["stages"].append({"n_trials": n, "n_success": s, "P": s / n if n else float("nan"), "se_boot": se,
                                 "se_binom": math.sqrt((s / n) * (1 - s / n) / n) if n else float("nan")})
    fl_per = [x["flux"].get("flux", float("nan")) for x in rep_out]
    pooled["flux_se_replicas"] = float(np.std(fl_per, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan")
    Ps = [s["P"] for s in pooled["stages"]]
    pooled["rate"], pooled["rate_se_propagated"] = fc.rate_from_parts(pooled["flux"], Ps, pooled["flux_se_replicas"],
                                                                       [s["se_boot"] for s in pooled["stages"]])
    last_succ = sum(x["stages"][-1].get("n_success", 0) for x in rep_out) if rep_out else 0
    out = {"replicas": rep_out, "combined_replicas": comb, "pooled": pooled, "total_steps": tot_steps,
           "total_cpu_s": tot_cpu, "final_stage_successes": last_succ,
           "cost_steps_per_final_crossing": tot_steps / last_succ if last_succ else float("nan"),
           "cost_cpu_s_per_final_crossing": tot_cpu / last_succ if last_succ else float("nan")}
    # committor
    for fn in sorted(os.listdir(work)) if os.path.isdir(work) else []:
        if fn.startswith("committor_L") and fn.endswith(".jsonl"):
            out[fn[:-6]] = fc.committor_analysis(fc.read_jsonl(os.path.join(work, fn)))
    with open(os.path.join(work, "report.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = ["run %s: %d replicas x %d walkers" % (cfg.get("name", work), R, W), ""]
    lines.append("flux per replica (per step): " + ", ".join(fmt(x["flux"].get("flux")) for x in rep_out)
                 + "  (crossings: " + ", ".join(str(x["flux"].get("n_cross")) for x in rep_out) + ")")
    lines.append("pooled flux %s +- %s (replica spread)" % (fmt(pooled["flux"]), fmt(pooled["flux_se_replicas"])))
    for i, s in enumerate(pooled["stages"]):
        lines.append("P(L%d->L%d) = %s +- %s (boot), binomial %s, %d/%d" % (i, i + 1, fmt(s["P"]), fmt(s["se_boot"]), fmt(s["se_binom"]),
                                                                          s["n_success"], s["n_trials"]))
    lines.append("rate pooled %s +- %s (propagated)" % (fmt(pooled["rate"]), fmt(pooled["rate_se_propagated"])))
    lines.append("rate per replica: " + ", ".join(fmt(x["rate"]) for x in rep_out))
    if "mean" in comb:
        lines.append("rate replica mean %s +- %s (se of %d replicas), geometric mean %s, rel spread %s" % (
            fmt(comb["mean"]), fmt(comb.get("se")), comb["n_rep"], fmt(comb["geo_mean"]), fmt(comb.get("rel_spread"))))
    lines.append("cost: %.3g steps total, %.3g cpu-s, %s steps per final-state crossing" % (
        tot_steps, tot_cpu, fmt(out["cost_steps_per_final_crossing"])))
    for k in out:
        if k.startswith("committor_L"):
            c = out[k]
            lines.append("%s: %s (p_mean %s, p-value %s, %d confs)" % (k, c.get("verdict"), fmt(c.get("p_mean")), fmt(c.get("p_value")), c.get("n_confs", 0)))
    txt = "\n".join(lines)
    with open(os.path.join(work, "report.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("phase", choices=["flux", "stages", "committor", "report"])
    ap.add_argument("--deadline", type=float, default=None, help="seconds of wall time after which no new work starts")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"flux": phase_flux, "stages": phase_stages, "committor": phase_committor, "report": phase_report}[args.phase](cfg, args)


if __name__ == "__main__":
    main()
