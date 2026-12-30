"""Load chunked VMMC umbrella runs and evaluate the pre-registered gates (PLAN.md section 4, E1-E9 subset).

A 'set' = runs of one (system, temperature) with the same state space.  The gates here are the lane's own
implementation (numpy only); they are to be cross-checked against enh/diagnostics when its READY file exists.
Gate numbers (HYPOTHESIS thresholds fixed in PROTOCOL_vmmc.md before data):
  E1 two-sided: per side >= 2 runs; |<s>_A - <s>_B| <= 2 SEM (block bootstrap of the pooled sides) and KS <= 0.2
  E2 burn-in = Chodera; drift between halves of the remainder <= 1 SEM (of the bound indicator / state mean)
  E3 ESS >= 50 per bin used for a free energy (samples thinned by 2 tau_int) ; run length >= 20 tau_int
  E4 block-bootstrap 95 % interval of each reported dG <= 2 kT, plateau of the error with block length
  E5 halves/seeds profile agreement |dF| <= 2 kT on bins with ESS >= 30; WHAM vs MBAR <= 0.5 kT
  E6 threshold robustness of dG (thresholds given by the caller) within 2 kT
  E9 control tolerance: evaluated by the caller against the reference
"""
import glob
import json
import os

import numpy as np

import vmmc_tools as vt


def load_run(rundir, nop):
    """Concatenate the energy.dat of all completed chunks.  Returns dict(states (T,nop), w (T,), step-offset)."""
    chunks = sorted(d for d in glob.glob(os.path.join(rundir, "c[0-9][0-9][0-9]")) if os.path.exists(os.path.join(d, "done")))
    st, w, U = [], [], []
    for k, d in enumerate(chunks):
        e = vt.read_energy(os.path.join(d, "energy.dat"), nop)
        sl = slice(0, None) if k == 0 else slice(1, None)      # first line of a chunk repeats the last state
        st.append(e["states"][sl])
        w.append(e["w"][sl])
        U.append(e["U"][sl])
    run = json.load(open(os.path.join(rundir, "run.json")))
    return dict(name=run["name"], side=run.get("side", "?"), T=run["T"], seed=run["seed"], nchunks=len(chunks),
                states=np.concatenate(st), w=np.concatenate(w), U=np.concatenate(U), rundir=rundir,
                weights_file=os.path.join(rundir, "weights.txt"), print_every=None)


def check_op_series(rundir, nop):
    """Consistency of the internal OP state (energy.dat) with the from-scratch order_parameters observable
    (op_series.dat).  Returns (n_compared, n_mismatch).  The two files share steps that are multiples of
    check_every; the energy file has one more column block."""
    run = json.load(open(os.path.join(rundir, "run.json")))
    tot = bad = 0
    for d in sorted(glob.glob(os.path.join(rundir, "c[0-9][0-9][0-9]"))):
        if not os.path.exists(os.path.join(d, "done")):
            continue
        e = np.loadtxt(os.path.join(d, "energy.dat"), ndmin=2)
        o = np.loadtxt(os.path.join(d, "op_series.dat"), ndmin=2)
        steps_e = e[:, 0].astype(np.int64)
        steps_o = o[:, 0].astype(np.int64) if False else None
        # op_series.dat has no step column: one row per check_every steps starting at step 0
        ce = int(round(e[1, 0] - e[0, 0]))
        # infer the ratio from the number of rows
        ratio = max(int(round((len(e) - 1) / max(len(o) - 1, 1))), 1)
        sub = e[::ratio][: len(o)]
        n = min(len(sub), len(o))
        mism = int(np.sum(np.any(sub[:n, -1 - nop:-1].astype(int) != o[:n, :nop].astype(int), axis=1)))
        tot += n
        bad += mism
    return tot, bad


def prepare(rundirs, nop, space=None, nmin_burn=50, series_op=0):
    """Load runs, detect equilibration per run, build RunSet.  Returns (RunSet, info list)."""
    space = space or vt.StateSpace()
    runs, info = [], []
    wcache = {}
    for rd in rundirs:
        r = load_run(rd, nop)
        ids = space.ids(r["states"])
        ser = r["states"][:, series_op].astype(float)       # ordered OP value, not the arbitrary state id
        t0, g, neff = vt.detect_equilibration(ser, nmin=nmin_burn)
        r["ids_all"] = ids
        r["t0"] = t0
        r["ids"] = ids[t0:]
        r["tau"] = vt.tau_int(ser[t0:])
        wd = vt.read_weights(r["weights_file"], nop)
        r["wd"] = wd
        runs.append(r)
        info.append(dict(name=r["name"], side=r["side"], n=len(ids), t0=t0, tau=r["tau"], neff=neff))
    S = len(space)
    for r in runs:
        r["wvec"] = np.array([r["wd"].get(s, 0.0) for s in space.states])
    # extend wvec if states were added after earlier runs (space grows in ids(); wvec built after all loaded)
    return vt.RunSet(space, runs), info


def ess_thinned(rs, tau_all=None):
    """number of samples per state on series thinned by 2 tau_int (tau per run)"""
    S = rs.S
    out = np.zeros(S)
    for r in rs.runs:
        step = max(int(np.ceil(2 * r["tau"])), 1)
        out += np.bincount(r["ids"][::step], minlength=S)
    return out


def side_split(rs):
    sides = sorted(set(r["side"] for r in rs.runs))
    return sides, {sd: [i for i, r in enumerate(rs.runs) if r["side"] == sd] for sd in sides}


def sub_runset(rs, idx):
    return vt.RunSet(rs.space, [rs.runs[i] for i in idx])


def half_runset(rs, which):
    """first (0) or second (1) half of every run's post-burn-in series"""
    runs = []
    for r in rs.runs:
        n = len(r["ids"])
        h = dict(r)
        h["ids"] = r["ids"][: n // 2] if which == 0 else r["ids"][n // 2:]
        runs.append(h)
    return vt.RunSet(rs.space, runs)


def free_energy_profile(p, kT=1.0):
    p = np.asarray(p, float)
    with np.errstate(divide="ignore"):
        return -kT * np.log(p / p.max())
