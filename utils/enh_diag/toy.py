"""Toy system B8: exact two-state double well and samplers with known answers (validation targets for UMBREX, FFS, MSM).

Potential V(x) = v0 (x^2 - 1)^2 in units of kT (kT = 1), overdamped diffusion constant D (time unit set by D = 1).
Everything is deterministic given its seed.  PROTOCOL_diag.md section 5.

  DoubleWell          exact p(x), mean first-passage time, Kramers rate, exact FFS-type rate and interface probabilities
  metropolis_window   per-move biased Metropolis (the VMMC-style design: the bias acts on every move)
  block_filter_window block accept/reject filter on the UNBIASED kernel (the failed earlier design)
  window_exchange     window-exchange sampler with selectable swap rule (correct or deliberately wrong)
  langevin            overdamped Langevin (Euler-Maruyama), many walkers in parallel
  ffs                 forward-flux sampling on the double well
  Markov chains       reversible chains with known T, simulate, non-Markov lumped chain for the CK negative control
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .exchange import ExchangeLog

_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class DoubleWell:
    v0: float = 6.0
    D: float = 1.0
    kT: float = 1.0

    # -- potential
    def V(self, x):
        x = np.asarray(x, float)
        return self.v0 * (x * x - 1.0) ** 2

    def dV(self, x):
        x = np.asarray(x, float)
        return 4.0 * self.v0 * x * (x * x - 1.0)

    @property
    def barrier(self):
        return self.v0

    def grid(self, lo=-2.6, hi=2.6, n=20001):
        return np.linspace(lo, hi, n)

    # -- equilibrium
    def p_grid(self, x=None):
        x = self.grid() if x is None else np.asarray(x, float)
        w = np.exp(-self.V(x) / self.kT)
        return x, w / _trapz(w, x)

    def p_bins(self, edges):
        """Exact probability of each bin [edges[i], edges[i+1]) by quadrature."""
        x, p = self.p_grid(self.grid(edges[0], edges[-1], 40001))
        # p is normalised on [edges[0], edges[-1]]; renormalise on the full line (tails are negligible for |x| > 2.6)
        xf, pf = self.p_grid()
        norm = _trapz(np.exp(-self.V(xf) / self.kT), xf)
        w = np.exp(-self.V(x) / self.kT) / norm
        cum = cumulative_trapezoid(w, x, initial=0.0)
        return np.diff(np.interp(edges, x, cum))

    def prob_right(self):
        """P(x > 0) at equilibrium (1/2 by symmetry)."""
        return 0.5

    # -- dynamics, exact quantities (overdamped, D constant)
    def kramers_rate(self):
        """Kramers (overdamped) rate of one-way hopping: sqrt(V''(a) |V''(b)|)/(2 pi gamma) exp(-dV/kT), gamma = kT/D."""
        va = 8.0 * self.v0            # V''(+-1)
        vb = 4.0 * self.v0            # |V''(0)|
        gamma = self.kT / self.D
        return math.sqrt(va * vb) / (2.0 * math.pi * gamma) * math.exp(-self.v0 / self.kT)

    def mfpt(self, x0, x_target, lo=-3.0, n=40001):
        """Mean first-passage time from x0 to x_target (> x0), reflecting wall at `lo`."""
        y = np.linspace(lo, x_target, n)
        inner = cumulative_trapezoid(np.exp(-self.V(y) / self.kT), y, initial=0.0)
        outer = np.exp(self.V(y) / self.kT) * inner
        cum = cumulative_trapezoid(outer, y, initial=0.0)
        return float((cum[-1] - np.interp(x0, y, cum)) / self.D)

    def committor_ab(self, x, lam_a, lam_b):
        """Probability to reach lam_b before lam_a from x in [lam_a, lam_b]."""
        y = np.linspace(lam_a, lam_b, 20001)
        c = cumulative_trapezoid(np.exp(self.V(y) / self.kT), y, initial=0.0)
        return np.interp(x, y, c / c[-1])

    def ffs_exact(self, lam_a, interfaces, lam_b):
        """Exact FFS-type quantities for A = {x <= lam_a}, B = {x >= lam_b} and interfaces lam_0 < ... < lam_n = lam_b:
        interface probabilities P(lam_{i+1} before lam_a | lam_i) and the rate
        k = D / [ int_{lam_a}^{lam_b} e^{V} dx * int e^{-V} (1 - h) dx ]  (h = committor, 0 in A, 1 in B)."""
        probs = []
        for i in range(len(interfaces) - 1):
            probs.append(float(self.committor_ab(interfaces[i], lam_a, interfaces[i + 1])))
        x = np.linspace(-4.0, lam_b, 80001)
        h = np.where(x <= lam_a, 0.0, self.committor_ab(np.clip(x, lam_a, lam_b), lam_a, lam_b))
        iv = _trapz(np.exp(self.V(np.linspace(lam_a, lam_b, 40001)) / self.kT), np.linspace(lam_a, lam_b, 40001))
        pa = _trapz(np.exp(-self.V(x) / self.kT) * (1.0 - h), x)
        return dict(interface_probs=probs, rate=float(self.D / (iv * pa)), p_total=float(np.prod(probs)))


# ---------------------------------------------------------------- bias helpers
def harmonic_u(centers, kappas):
    """Callable u(k, x) = 0.5 kappa_k (x - c_k)^2 (reduced bias energy), usable by exchange.swap_rule_check."""
    c = np.asarray(centers, float)
    kap = np.broadcast_to(np.asarray(kappas, float), c.shape)

    def u(k, x):
        return 0.5 * kap[k] * (np.asarray(x, float) - c[k]) ** 2
    return u


# ---------------------------------------------------------------- Metropolis kernels (vectorised over replicas)
def _metropolis_steps(well, x, n_steps, step, rng, u_bias=None):
    """n_steps of Metropolis with symmetric Gaussian proposals on V/kT (+ optional per-replica bias u_bias(x))."""
    x = x.copy()
    e = well.V(x) / well.kT + (0.0 if u_bias is None else u_bias(x))
    for _ in range(n_steps):
        y = x + step * rng.standard_normal(x.shape)
        ey = well.V(y) / well.kT + (0.0 if u_bias is None else u_bias(y))
        acc = rng.random(x.shape) < np.exp(np.minimum(0.0, e - ey))
        x = np.where(acc, y, x)
        e = np.where(acc, ey, e)
    return x


def metropolis_window(well, center, kappa, x0, n_blocks, steps_per_block, seed, step=0.25, n_chains=1):
    """Per-move biased Metropolis in one umbrella window; returns x[b, chain] sampled every block."""
    rng = np.random.default_rng(seed)
    x = np.full(n_chains, float(x0))
    out = np.empty((n_blocks, n_chains))
    ub = lambda z: 0.5 * kappa * (z - center) ** 2
    for b in range(n_blocks):
        x = _metropolis_steps(well, x, steps_per_block, step, rng, ub)
        out[b] = x
    return out


def block_filter_window(well, center, kappa, x0, n_blocks, steps_per_block, seed, step=0.25, n_chains=1):
    """Block accept/reject filter: run a block of the UNBIASED kernel, accept its end state with min(1, W(y)/W(x)).

    Exact for the biased distribution (the unbiased kernel is reversible for it) but the bias never pushes: this is the
    design that failed in an earlier run.  Returns x[b, chain]; also reports the block acceptance."""
    rng = np.random.default_rng(seed)
    x = np.full(n_chains, float(x0))
    out = np.empty((n_blocks, n_chains))
    acc_tot = 0
    for b in range(n_blocks):
        y = _metropolis_steps(well, x, steps_per_block, step, rng)
        lr = -0.5 * kappa * ((y - center) ** 2 - (x - center) ** 2)
        acc = rng.random(x.shape) < np.exp(np.minimum(0.0, lr))
        acc_tot += int(acc.sum())
        x = np.where(acc, y, x)
        out[b] = x
    return out, acc_tot / (n_blocks * n_chains)


# ---------------------------------------------------------------- window exchange
SWAP_RULES = ("correct", "always", "sign_flip", "half")


def _swap_lr(rule, uk, ukp1, xa, xb):
    """log acceptance ratio for exchanging configurations xa (window k) and xb (window k+1)."""
    lr = -(uk(xb) + ukp1(xa)) + (uk(xa) + ukp1(xb))
    if rule == "correct":
        return lr
    if rule == "always":
        return np.zeros_like(lr)
    if rule == "sign_flip":
        return -lr
    if rule == "half":                      # forgets the bias term of the upper window
        return -(uk(xb) - uk(xa))
    raise ValueError(rule)


def window_exchange(well, centers, kappa, n_blocks, steps_per_block, seed, kernel="per_move", swap_rule="correct",
                    x0=-1.0, step=0.25, parity_start=0):
    """Replica exchange between harmonic windows on the double well.

    kernel: 'per_move' (bias in every move) or 'block_filter' (unbiased block + accept/reject, the failed design).
    Returns an ExchangeLog (pre-swap coordinates and post-swap assignment) and the swap-trial statistics."""
    rng = np.random.default_rng(seed)
    centers = np.asarray(centers, float)
    K = centers.size
    kap = np.broadcast_to(np.asarray(kappa, float), centers.shape)
    x = np.full(K, float(x0))                      # configuration of replica r
    assign = np.arange(K)                          # assign[w] = replica in window w
    X = np.empty((n_blocks, K))
    A = np.empty((n_blocks, K), dtype=int)
    att = np.zeros(K - 1)
    acc = np.zeros(K - 1)
    for b in range(n_blocks):
        c_rep = np.empty(K)
        k_rep = np.empty(K)
        c_rep[assign] = centers
        k_rep[assign] = kap                        # per-replica window parameters
        if kernel == "per_move":
            x = _metropolis_steps(well, x, steps_per_block, step, rng, lambda z: 0.5 * k_rep * (z - c_rep) ** 2)
        elif kernel == "block_filter":
            y = _metropolis_steps(well, x, steps_per_block, step, rng)
            lr = -0.5 * k_rep * ((y - c_rep) ** 2 - (x - c_rep) ** 2)
            ok = rng.random(K) < np.exp(np.minimum(0.0, lr))
            x = np.where(ok, y, x)
        else:
            raise ValueError(kernel)
        X[b] = x[assign]
        for k in range((b + parity_start) % 2, K - 1, 2):
            ra, rb = assign[k], assign[k + 1]
            uk = lambda z, k=k: 0.5 * kap[k] * (z - centers[k]) ** 2
            uk1 = lambda z, k=k: 0.5 * kap[k + 1] * (z - centers[k + 1]) ** 2
            lr = float(_swap_lr(swap_rule, uk, uk1, np.array([x[ra]]), np.array([x[rb]]))[0])
            att[k] += 1
            if lr >= 0 or rng.random() < math.exp(lr):
                assign[k], assign[k + 1] = rb, ra
                acc[k] += 1
        A[b] = assign
    stats = dict(swap_acceptance=np.where(att > 0, acc / np.maximum(att, 1), np.nan).tolist())
    return ExchangeLog(X, A, parity_start), stats


# ---------------------------------------------------------------- Langevin and FFS
def langevin(well, x0, n_steps, dt, seed, record_every=1):
    """Overdamped Langevin (Euler-Maruyama) of many walkers; returns x[t, walker] every `record_every` steps."""
    rng = np.random.default_rng(seed)
    x = np.array(np.atleast_1d(x0), float)
    nrec = n_steps // record_every
    out = np.empty((nrec, x.size))
    sig = math.sqrt(2.0 * well.D * dt)
    drift = well.D / well.kT * dt
    j = 0
    for t in range(1, n_steps + 1):
        x = x - drift * well.dV(x) + sig * rng.standard_normal(x.shape)
        if t % record_every == 0:
            out[j] = x
            j += 1
    return out


def ffs(well, lam_a, interfaces, lam_b, seed, dt=1e-3, n_walkers=200, n_steps0=20000, n_trials=2000, max_steps=200000,
        n_flux_groups=4):
    """Direct forward-flux sampling on the double well (A = x <= lam_a, B = x >= lam_b = interfaces[-1]).

    Stage 0: n_walkers in A for n_steps0 steps, count effective crossings of interfaces[0] (last visited A); walkers
    that reach B are put back at the well bottom.  Later stages: n_trials trials from stored crossing points to the next
    interface, failure = return to A.  Returns the flux estimates (per walker group), the interface probabilities with
    binomial errors and the rate."""
    if not (lam_a < interfaces[0] < interfaces[-1] and abs(interfaces[-1] - lam_b) < 1e-12
            and all(a < b for a, b in zip(interfaces[:-1], interfaces[1:]))):
        raise ValueError("need lam_a < interfaces[0] < ... < interfaces[-1] == lam_b")
    rng = np.random.default_rng(seed)
    sig = math.sqrt(2.0 * well.D * dt)
    drift = well.D / well.kT * dt
    lam0 = interfaces[0]
    x = np.full(n_walkers, -1.0)
    armed = np.ones(n_walkers, bool)
    ncross = np.zeros(n_walkers)
    stored = []
    for _ in range(n_steps0):
        xn = x - drift * well.dV(x) + sig * rng.standard_normal(n_walkers)
        crossed = armed & (xn >= lam0)
        ncross += crossed
        if crossed.any() and len(stored) < 20000:
            stored.extend(xn[crossed].tolist())
        armed = np.where(crossed, False, armed)
        armed = np.where(xn <= lam_a, True, armed)
        reset = xn >= lam_b
        xn = np.where(reset, -1.0, xn)
        armed = np.where(reset, True, armed)
        x = xn
    t_walker = n_steps0 * dt
    groups = np.array_split(np.arange(n_walkers), n_flux_groups)
    flux_groups = [float(ncross[g].sum() / (len(g) * t_walker)) for g in groups]
    flux = float(ncross.sum() / (n_walkers * t_walker))
    probs, errs = [], []
    pts = np.array(stored)
    if pts.size == 0:
        return dict(flux=flux, flux_groups=flux_groups, interface_probs=[], interface_prob_err=[], rate=0.0, n_stored=0)
    for i in range(len(interfaces) - 1):
        start = rng.choice(pts, size=n_trials, replace=True)
        xx = start.copy()
        alive = np.ones(n_trials, bool)
        succ = np.zeros(n_trials, bool)
        for _ in range(max_steps):
            xx = np.where(alive, xx - drift * well.dV(xx) + sig * rng.standard_normal(n_trials), xx)
            hit = alive & (xx >= interfaces[i + 1])
            fail = alive & (xx <= lam_a)
            succ |= hit
            alive &= ~(hit | fail)
            if not alive.any():
                break
        p = float(succ.mean())
        probs.append(p)
        errs.append(math.sqrt(max(p * (1 - p), 1e-12) / n_trials))
        pts = xx[succ] if succ.sum() > 0 else pts
        if succ.sum() == 0:
            break
    rate = flux * float(np.prod(probs)) if len(probs) == len(interfaces) - 1 else 0.0
    return dict(flux=flux, flux_groups=flux_groups, interface_probs=probs, interface_prob_err=errs, rate=rate,
                n_stored=int(len(stored)))


# ---------------------------------------------------------------- Markov chains with known transition matrix
def birth_death_chain(n_states=6, rate=0.3, bias=None):
    """Reversible birth-death chain with stationary distribution pi (`bias` = log weights, default flat); Metropolis
    rates `rate * min(1, pi_j / pi_i)` keep detailed balance exactly.  Returns (T, pi)."""
    pi = np.ones(n_states) if bias is None else np.exp(np.asarray(bias, float))
    pi = pi / pi.sum()
    T = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        T[i, i + 1] = rate * min(1.0, pi[i + 1] / pi[i])
        T[i + 1, i] = rate * min(1.0, pi[i] / pi[i + 1])
    T[np.diag_indices(n_states)] = 1.0 - T.sum(axis=1)
    return T, pi


def random_reversible_chain(n_states, seed, sparsity=0.5):
    rng = np.random.default_rng(seed)
    W = rng.random((n_states, n_states)) * (rng.random((n_states, n_states)) < sparsity)
    W = W + W.T + np.eye(n_states) * 0.5 + 1e-3
    T = W / W.sum(axis=1, keepdims=True)
    pi = W.sum(axis=1) / W.sum()
    return T, pi


def simulate_chain(T, n_steps, seed, x0=0):
    T = np.asarray(T, float)
    cum = np.cumsum(T, axis=1)
    rng = np.random.default_rng(seed)
    u = rng.random(n_steps)
    x = np.empty(n_steps, dtype=int)
    s = x0
    for t in range(n_steps):
        s = int(np.searchsorted(cum[s], u[t], side="right"))
        s = min(s, T.shape[0] - 1)
        x[t] = s
    return x


def lumped_non_markov_chain(n_steps, seed, eps=0.10, to_trap=0.30, trap_exit=0.02):
    """Two observed states A, B built from four hidden states (A1, A2, B1, B2).  A2/B2 are slow traps reachable only via
    A1/B1 and from which the only way out is back to A1/B1, so the OBSERVED process has memory (two residence-time
    scales): its Chapman-Kolmogorov test must fail at lag 1.  Returns (observed, hidden)."""
    T = np.zeros((4, 4))
    T[0] = [1.0 - to_trap - eps, to_trap, eps, 0.0]            # A1 -> A1, A2, B1
    T[1] = [trap_exit, 1.0 - trap_exit, 0.0, 0.0]               # A2 -> A1
    T[2] = [eps, 0.0, 1.0 - to_trap - eps, to_trap]
    T[3] = [0.0, 0.0, trap_exit, 1.0 - trap_exit]
    h = simulate_chain(T, n_steps, seed)
    return (h >= 2).astype(int), h
