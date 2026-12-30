"""Analysis tools for native VMMC umbrella runs (lane VMMCUMB, branch enh/vmmc-umbrella).

numpy only.  A VMMC run with `umbrella_sampling = 1` samples p_biased(s) ~ p(s) * w(s) where s is the
(discrete) order-parameter state and w the weights file (acceptance factor w_new/w_old per trial move,
VMMC_CPUBackend.cpp:1405-1408).  Everything here works on the time series that the run writes to
energy.dat (columns: step, U/N, ..., <state_1 .. state_k>, weight; the state and the weight of the *backend*
are printed, so they are the internally tracked order parameter) and on the weights files.

Estimators
  * wham_discrete: multi-run WHAM for a discrete state space (runs may have different weights files).
  * mbar_discrete: MBAR on the same data (self-consistent free energies of the K biased ensembles, then
    the reweighted p(s)); used as an independent algebraic cross-check of WHAM.
  * block_bootstrap: circular block bootstrap of every run, blocks >= 2 tau_int.
  * detect_equilibration: Chodera (2016) maximisation of the effective sample size.
"""
import math
import os
import re

import numpy as np


# ----------------------------------------------------------------------------- file readers
def read_energy(path, nop):
    """Parse energy.dat of a VMMC umbrella run.  Returns dict(step, U, states (T,nop) int, w (T,))."""
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] < 2 + nop + 1:
        raise ValueError("%s: %d columns, need >= %d for nop=%d" % (path, a.shape[1], 3 + nop, nop))
    return dict(step=a[:, 0].astype(np.int64), U=a[:, 1], states=a[:, -1 - nop:-1].astype(int), w=a[:, -1])


def read_weights(path, nop):
    """weights file -> dict state tuple -> weight.  One line per state: nop integers then the weight."""
    out = {}
    for ln, line in enumerate(open(path), 1):
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if len(t) != nop + 1:
            raise ValueError("%s line %d: %d fields, expected %d" % (path, ln, len(t), nop + 1))
        out[tuple(int(x) for x in t[:nop])] = float(t[nop])
    return out


def write_weights(path, w, header=None):
    """w: dict state tuple -> weight.  Written sorted with the FIRST order parameter varying fastest (as Weights.cpp)."""
    keys = sorted(w, key=lambda s: tuple(reversed(s)))
    with open(path, "w") as f:
        if header:
            for h in header.splitlines():
                f.write("# " + h + "\n")
        for s in keys:
            f.write(" ".join(str(i) for i in s) + " %.12g\n" % w[s])


def read_hist(path, nop):
    """last_hist.dat -> (etemps, states list, counts, rdata, erdata (ntemps, nstates)).  rdata = sum 1/w."""
    etemps, rows = [], []
    for line in open(path):
        if line.startswith("#"):
            m = re.search(r"extr\. Ts:(.*)$", line)
            if m:
                etemps = [float(x) for x in m.group(1).split()]
            continue
        t = line.split()
        if t:
            rows.append(t)
    states = [tuple(int(x) for x in r[:nop]) for r in rows]
    vals = np.array([[float(x) for x in r[nop:]] for r in rows])
    return etemps, states, vals[:, 0], vals[:, 1], vals[:, 2:].T


# ----------------------------------------------------------------------------- time-series statistics
def tau_int(x, c=5.0, maxlag=None):
    """Integrated autocorrelation time (Sokal automatic window), in samples; returns >= 0.5."""
    x = np.asarray(x, float)
    n = len(x)
    x = x - x.mean()
    if n < 8 or x.var() == 0:
        return 0.5 if x.var() == 0 else float(n)
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, m)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    maxlag = maxlag or n // 2
    tau = 0.5
    for k in range(1, maxlag):
        tau += acf[k]
        if k >= c * tau:
            break
    return max(tau, 0.5)


def detect_equilibration(x, nmin=50, ncand=60):
    """Chodera (JCTC 12, 1799 (2016)): t0 maximising N_eff(t0) = (T - t0)/g(t0), g = 2 tau_int.
    Returns (t0, g, n_eff)."""
    x = np.asarray(x, float)
    T = len(x)
    if T < 2 * nmin:
        return 0, 2 * tau_int(x), T / (2 * tau_int(x))
    best = (0, None, -1.0)
    for t0 in np.unique(np.linspace(0, T - nmin, ncand).astype(int)):
        g = 2.0 * tau_int(x[t0:])
        neff = (T - t0) / max(g, 1.0)
        if neff > best[2]:
            best = (int(t0), g, neff)
    return best


# ----------------------------------------------------------------------------- WHAM / MBAR on a discrete state space
class StateSpace:
    """Maps state tuples to integer ids."""

    def __init__(self, states=None):
        self.id = {}
        self.states = []
        for s in states or []:
            self.add(s)

    def add(self, s):
        s = tuple(s)
        if s not in self.id:
            self.id[s] = len(self.states)
            self.states.append(s)
        return self.id[s]

    def ids(self, arr):
        return np.array([self.add(r) for r in arr], int)

    def __len__(self):
        return len(self.states)


def wham_discrete(counts, wmat, niter=20000, tol=1e-12):
    """counts: (R, S) number of samples of run r in state s; wmat: (R, S) weights of run r for state s
    (0 = state not allowed).  Solves p(s) = sum_r n_r(s) / sum_r N_r w_r(s) / Z_r, Z_r = sum_s w_r(s) p(s).
    Returns (p normalised to 1, Z_r)."""
    counts = np.asarray(counts, float)
    wmat = np.asarray(wmat, float)
    N = counts.sum(1)
    num = counts.sum(0)
    R, S = counts.shape
    Z = np.ones(R)
    p = np.ones(S) / S
    for _ in range(niter):
        den = (N[:, None] * wmat / Z[:, None]).sum(0)
        pn = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        pn /= pn.sum()
        Zn = wmat @ pn
        if np.max(np.abs(np.log(Zn / Z))) < tol and np.max(np.abs(pn - p)) < tol * 1e-3:
            p, Z = pn, Zn
            break
        p, Z = pn, Zn
    return p, Z


def mbar_discrete(sample_state, sample_run, wmat, niter=5000, tol=1e-10):
    """MBAR (Shirts and Chodera 2008) on individual samples.  sample_state: (n,) state ids; sample_run: (n,)
    run index; wmat (R,S): reduced bias of run r is u_r(s) = -ln w_r(s).  Returns p(s) normalised to 1.
    States with w_r(s) = 0 in some run get probability 0 under that run (handled with logs, -inf)."""
    wmat = np.asarray(wmat, float)
    R, S = wmat.shape
    N = np.bincount(sample_run, minlength=R).astype(float)
    with np.errstate(divide="ignore"):
        lw = np.log(wmat)                                   # log weight = -u
    # unbiased 'reduced free energy' f_r = -ln Z_r with Z_r = sum_s w_r(s) p(s); sample weights W_n(s_n)
    # self-consistent: p(s) ~ #samples(s) / sum_r N_r w_r(s)/Z_r  (identical stationary point as WHAM for discrete s);
    # to keep this an independent code path we iterate on log f_r with the per-sample denominators.
    f = np.zeros(R)
    lw_s = lw[:, sample_state]                              # (R, n)
    for _ in range(niter):
        a = lw_s + (np.log(N) + f)[:, None]                 # ln N_r w_r(s_n) e^{f_r}   (e^{f_r} = 1/Z_r)
        m = np.max(a, axis=0)
        lden = m + np.log(np.exp(a - m).sum(0))             # ln sum_r N_r w_r(s_n)/Z_r
        wn = -lden                                          # ln unnormalised weight of sample n
        # new Z_r = sum_n w_r(s_n) * exp(wn)   (so that sum_s w_r(s)p(s) with p = sum_n delta * exp(wn))
        b = lw_s + wn[None, :]
        mb = np.max(b, axis=1)
        lZ = mb + np.log(np.exp(b - mb[:, None]).sum(1))
        fn = -lZ
        d = np.max(np.abs(fn - f))
        f = fn
        if d < tol:
            break
    p = np.zeros(S)
    np.add.at(p, sample_state, np.exp(wn - wn.max()))
    return p / p.sum()


def block_indices(n, L, rng):
    """circular block bootstrap indices of length n with block length L"""
    nb = int(math.ceil(n / L))
    starts = rng.integers(0, n, nb)
    idx = (starts[:, None] + np.arange(L)[None, :]) % n
    return idx.ravel()[:n]


class RunSet:
    """A set of (post burn-in) runs on a common state space.

    runs: list of dict(ids=state-id series (post burn-in), run_w=weights vector (S,), side=str, name=str)
    """

    def __init__(self, space, runs):
        self.space = space
        self.runs = runs
        self.S = len(space)

    def counts(self, idx_list=None):
        c = np.zeros((len(self.runs), self.S))
        for r, run in enumerate(self.runs):
            ids = run["ids"] if idx_list is None else run["ids"][idx_list[r]]
            c[r] = np.bincount(ids, minlength=self.S)
        return c

    def wmat(self):
        return np.array([r["wvec"] for r in self.runs])

    def p(self, idx_list=None):
        p, _ = wham_discrete(self.counts(idx_list), self.wmat())
        return p

    def bootstrap(self, nboot, block_by_run, seed=0, fun=None):
        """returns array of p (nboot,S) or of fun(p)"""
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(nboot):
            il = [block_indices(len(r["ids"]), block_by_run[i], rng) for i, r in enumerate(self.runs)]
            p = self.p(il)
            out.append(fun(p) if fun else p)
        return np.array(out)


def weighted_ks(pa, pb, order):
    """KS distance between two discrete distributions over an ordered state list (indices into p)."""
    ca = np.cumsum(pa[order])
    cb = np.cumsum(pb[order])
    return float(np.max(np.abs(ca / ca[-1] - cb / cb[-1])))


# ----------------------------------------------------------------------------- duplex helpers
KB_SU = 1.0  # energies in units of kT below; helpers take T in kelvin where needed


def box_concentration_molar(box_side_su, su_nm=0.8518):
    """1 / (N_A V) for one molecule in a cubic box of side box_side_su (simulation units)"""
    V_L = (box_side_su * su_nm * 1e-7) ** 3 * 1e-3    # side in cm, volume in cm^3, 1 L = 1000 cm^3
    return 1.0 / (6.02214076e23 * V_L)


def su_to_kelvin(T_su):
    return T_su * 3000.0


def kelvin_to_su(T_k):
    return T_k / 3000.0
