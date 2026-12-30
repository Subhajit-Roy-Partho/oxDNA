#!/usr/bin/env python3
"""Unbiased MD reference for FFS fluxes and first-hit rates of a distance coordinate, resolved at EVERY step.

    bf_cross.py run     --bin oxDNA --input input --op op.txt --start conf.dat --out DIR --walkers 24 --steps 6e7 [--chunk 2e6]
    bf_cross.py analyse --out DIR --warmup 2e6 [--stride 1]

Each walker is an MD trajectory (FFS_MD backend, so that the only stop condition, a hydrogen bond of the listed pairs, ends a
segment; the walker is then rewound to the start of that segment). The pair distance is printed every step to a FIFO and reduced
to the steps at which its *band* between the thresholds changes, which determines the band at every step exactly. Segments are
written atomically, a restarted run continues after the last complete one."""
import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import tempfile
import threading

import numpy as np

THR = np.array([2.0, 3.0, 5.0, 8.0, 9.0, 11.0, 14.0, 17.0])  # band b: THR[b-1] < d <= THR[b]


def band_of(d):
    return np.searchsorted(THR, d, side="left").astype(np.int8)


def read_input(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def run_segment(a, base, conf, seed, steps, refresh, pair):
    """Returns (change_steps, bands, steps_done, bonded, last_conf_text)."""
    d = tempfile.mkdtemp(prefix="bf_", dir=a.scratch)
    try:
        fifo = os.path.join(d, "dist.fifo")
        os.mkfifo(fifo)
        with open(os.path.join(d, "cond.txt"), "w") as f:
            f.write("condition1 = {\nnb >= 1\n}\n")
        inp = dict(base)
        inp.update({"sim_type": "FFS_MD", "backend": "CPU", "steps": "%d" % steps, "conf_file": conf,
                    "lastconf_file": os.path.join(d, "last.dat"), "seed": "%d" % seed, "refresh_vel": "1" if refresh else "0",
                    "restart_step_counter": "1", "order_parameters_file": os.path.abspath(a.op),
                    "ffs_file": os.path.join(d, "cond.txt"), "time_scale": "linear", "trajectory_file": "/dev/null", "energy_file": "/dev/null",
                    "print_conf_interval": "1e18", "print_energy_every": "1e18", "no_stdout_energy": "1",
                    "log_file": os.path.join(d, "log")})
        with open(os.path.join(d, "input"), "w") as f:
            for k, v in inp.items():
                f.write("%s = %s\n" % (k, v))
            f.write("data_output_1 = {\n name = %s\n print_every = 1\n col_1 = {\n type = distance\n particle_1 = %d\n"
                    " particle_2 = %d\n PBC = true\n }\n}\n" % (fifo, pair[0], pair[1]))
        p = subprocess.Popen([os.path.abspath(a.bin), "input"], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cs, bs, n, last, rest = [], [], 0, -1, b""

        def unblock():  # an oxDNA that dies before opening the FIFO would leave the reader blocked in open()
            p.wait()
            try:
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
        threading.Thread(target=unblock, daemon=True).start()
        with open(fifo, "rb") as f:
            while True:
                block = f.read(1 << 16)
                if not block:
                    break
                block = rest + block
                cut = block.rfind(b"\n") + 1
                rest = block[cut:]
                if not cut:
                    continue
                b = band_of(np.array(block[:cut].split(), dtype=np.float64))
                ch = np.nonzero(np.diff(b, prepend=last))[0]
                cs.append(ch + n)
                bs.append(b[ch])
                n += len(b)
                last = b[-1]
        if p.wait() != 0:
            raise RuntimeError("oxDNA failed: " + open(os.path.join(d, "log")).read()[-2000:])
        with open(os.path.join(d, "last.dat")) as f:
            text = f.read()
        done = int(round(float(re.match(r"\s*t\s*=\s*([0-9.eE+-]+)", text).group(1))))
        bonded = "Reached condition" in open(os.path.join(d, "log")).read()
        return np.concatenate(cs).astype(np.int64), np.concatenate(bs), n, done, bonded, text
    finally:
        shutil.rmtree(d, ignore_errors=True)


def walker(a, w):
    base = read_input(a.input)
    for k in ("topology", "seq_dep_file"):
        if k in base:
            base[k] = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(a.input)), base[k]))
    wd = os.path.abspath(os.path.join(a.out, "w%03d" % w))
    os.makedirs(wd, exist_ok=True)
    # resume: conf.dat is the end of the last segment that did not end with a bond (the rewind target otherwise)
    done, k, saved = 0, 0, os.path.join(wd, "conf.dat")
    while os.path.exists(os.path.join(wd, "seg%05d.npz" % k)):
        done += int(np.load(os.path.join(wd, "seg%05d.npz" % k))["steps"])
        k += 1
    conf = saved if os.path.exists(saved) else os.path.abspath(a.start)
    total, chunk = int(float(a.steps)), int(float(a.chunk))
    while done < total:
        seed = int(np.random.SeedSequence([a.seed, w, k]).generate_state(1)[0] & 0x7FFFFFFF)
        cs, bs, lines, steps, bonded, text = run_segment(a, base, conf, seed, min(chunk, total - done), conf == os.path.abspath(a.start), a.pair)
        if not bonded:
            tmp = os.path.join(wd, "conf.tmp")
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, saved)
            conf = saved
        tmp = os.path.join(wd, "tmp.npz")
        np.savez_compressed(tmp, cs=cs, bs=bs, lines=lines, steps=steps, bonded=bonded)
        os.replace(tmp, os.path.join(wd, "seg%05d.npz" % k))
        done += steps
        k += 1


def count_walker(segs, a_band, warmup=0, stride=1):
    """segs: list of (change_steps, bands, steps, bonded). Returns counts [L0, L1(d<=5), L2(d<=3), L3(d<=2)], time, bonds.
    L0 = d <= 8 (band <= 3); A = band >= a_band (4: d > 8, 6: d > 11). A level is counted at its first hit since A.
    A segment that ended with a bond is followed by a rewind: the labels return to their values at its start."""
    n = [0, 0, 0, 0]
    T, t0, bonds = 0, 0, 0
    armed, lev = False, 4   # lev: next level to be hit (4 = none pending)
    for cs, bs, steps, bonded in segs:
        saved = (armed, lev)
        if stride > 1:
            # band at the global steps that are multiples of the stride
            first = (-t0) % stride
            ts = np.arange(first, steps, stride)
            b = bs[np.searchsorted(cs, ts, side="right") - 1] if len(ts) else bs[:0]
            ch = np.nonzero(np.diff(b, prepend=-1))[0]
            times, bands = ts[ch], b[ch]
        else:
            times, bands = cs, bs
        for t, b in zip((times + t0).tolist(), bands.tolist()):
            count = t >= warmup
            if b >= a_band:
                armed, lev = True, 4
                continue
            if b <= 3 and armed:
                armed, lev = False, 1
                n[0] += count
            while lev < 4 and b <= 3 - lev:   # L1: band <= 2, L2: band <= 1, L3: band 0
                n[lev] += count
                lev += 1
        T += max(0, t0 + steps - max(t0, warmup))
        t0 += steps
        if bonded:
            bonds += t0 > warmup
            armed, lev = saved
    return n, T, bonds


def load_segments(wd):
    out = []
    for fn in sorted(glob.glob(os.path.join(wd, "seg*.npz"))):
        z = np.load(fn)
        out.append((z["cs"], z["bs"], int(z["steps"]), bool(z["bonded"])))
    return out


def ratio_jk(num, den):
    """ratio of sums with a jackknife standard error over walkers."""
    num, den = np.array(num, float), np.array(den, float)
    r = num.sum() / den.sum() if den.sum() else float("nan")
    W = len(num)
    jk = (num.sum() - num) / (den.sum() - den)
    return r, float(math.sqrt((W - 1) / W * np.sum((jk - jk.mean()) ** 2))) if W > 2 else float("nan")


def analyse(a):
    walkers = [load_segments(w) for w in sorted(glob.glob(os.path.join(a.out, "w*")))]
    walkers = [w for w in walkers if w]
    res = {"n_walkers": len(walkers), "stride": a.stride, "warmup": a.warmup}
    for name, a_band in (("A8", 4), ("A9", 5), ("A11", 6), ("A14", 7), ("A17", 8)):
        per = [count_walker(w, a_band, int(float(a.warmup)), a.stride) for w in walkers]
        T = [p[1] for p in per]
        n = [[p[0][i] for p in per] for i in range(4)]
        d = {"T": int(sum(T)), "counts_L0_L3": [int(sum(x)) for x in n], "bonds": int(sum(p[2] for p in per))}
        for key, num, den in (("flux", n[0], T), ("R1", n[1], T), ("R2", n[2], T), ("R3", n[3], T), ("P1", n[1], n[0]),
                              ("P2", n[2], n[1]), ("P3", n[3], n[2])):
            d[key], d[key + "_se"] = ratio_jk(num, den)
        res[name] = d
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse"])
    ap.add_argument("--out", required=True)
    for k in ("bin", "input", "op", "start"):
        ap.add_argument("--" + k)
    ap.add_argument("--walkers", type=int, default=1)
    ap.add_argument("--steps", default="1e6")
    ap.add_argument("--chunk", default="2e6")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pair", type=int, nargs=2, default=(20, 71))
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--warmup", default="0")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "analyse":
        analyse(a)
        return
    a.out = os.path.abspath(a.out)  # oxDNA runs in a scratch directory: every path given to it must be absolute
    if a.scratch:
        os.makedirs(a.scratch, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    ps = [mp.Process(target=walker, args=(a, w)) for w in range(a.walkers)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    if any(p.exitcode for p in ps):
        raise SystemExit("a walker failed")


if __name__ == "__main__":
    main()
