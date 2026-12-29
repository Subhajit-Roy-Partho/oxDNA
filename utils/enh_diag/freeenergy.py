"""WHAM, MBAR (own implementations), overlap matrix, delta-G with threshold robustness, Bayesian bootstrap.

Energies are reduced (kT).  `u[k, b]` is the reduced BIAS energy of window k at bin b, i.e. -log W_k(b); the
unbiased free energy is F = -ln p.  PROTOCOL_diag.md items C9-C11.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .timeseries import tau_int


def harmonic_bias(centers, kappas, x):
    """Reduced bias energy u[k, b] = 0.5 kappa_k (x_b - c_k)^2 for window centres/stiffnesses on points x."""
    c = np.asarray(centers, float)[:, None]
    k = np.broadcast_to(np.asarray(kappas, float), c.shape[:1])[:, None]
    return 0.5 * k * (np.asarray(x, float)[None, :] - c) ** 2


# ---------------------------------------------------------------- dual solver (shared by WHAM and MBAR)
def _dual(f, logn, u, w):
    """Convex dual S(f) = sum_n w_n ln sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k, its gradient and Hessian.

    logn: (K,), u: (K, n), w: (n,) multiplicities.  Returns S, grad, hess, lse, P."""
    a = logn[:, None] + f[:, None] - u
    lse = logsumexp(a, axis=0)
    P = np.exp(a - lse[None, :])
    nk = np.exp(logn)
    S = float(np.dot(w, lse) - np.dot(nk, f))
    pw = P * w[None, :]
    occ = pw.sum(axis=1)
    grad = occ - nk
    hess = np.diag(occ) - pw @ P.T
    return S, grad, hess, lse, P


@dataclass
class SolverInfo:
    converged: bool
    grad_norm: float          # max |grad_k| / sum(N_k)
    n_iter: int
    connected: bool           # the Hessian was non-degenerate at the solution (windows overlap into one component)
    method: str = "newton"


def _solve_dual(logn, u, w, f0=None, tol=1e-10, max_iter=500, self_consistent_steps=0):
    """Damped Newton on the dual with gauge f_0 = 0; falls back to L-BFGS if Newton stalls."""
    K = logn.size
    nk = np.exp(logn)
    ntot = nk.sum()
    f = np.zeros(K) if f0 is None else np.array(f0, float) - float(f0[0])
    # optional self-consistent iterations (classic MBAR/WHAM fixed point) for a robust start
    for _ in range(self_consistent_steps):
        a = logn[:, None] + f[:, None] - u
        lse = logsumexp(a, axis=0)
        # f_i = -ln sum_n w_n exp(-u_in) / D_n  with D_n = sum_k N_k exp(f_k - u_kn)
        f_new = -logsumexp(-u - lse[None, :] + np.log(np.where(w > 0, w, 1e-300))[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < 1e-8:
            f = f_new
            break
        f = f_new
    S, g, H, _lse, _P = _dual(f, logn, u, w)
    n_it = 0
    connected = True
    for n_it in range(1, max_iter + 1):
        gn = np.max(np.abs(g)) / ntot
        if gn < tol:
            break
        Hr = H[1:, 1:] + 1e-14 * ntot * np.eye(K - 1)
        try:
            step = np.linalg.solve(Hr, -g[1:])
        except np.linalg.LinAlgError:
            step = -g[1:]
            connected = False
        d = np.concatenate([[0.0], step])
        t = 1.0
        for _ in range(60):
            fn = f + t * d
            Sn, gnew, Hn, _l, _p = _dual(fn, logn, u, w)
            if Sn <= S + 1e-4 * t * np.dot(g, d) + 1e-12 * abs(S):
                break
            t *= 0.5
        else:
            break
        f, S, g, H = fn, Sn, gnew, Hn
    gn = np.max(np.abs(g)) / ntot
    method = "newton"
    if gn >= tol:        # fall back to L-BFGS then Newton again
        def fun(v):
            ff = np.concatenate([[0.0], v])
            s, gg, _h, _l, _p = _dual(ff, logn, u, w)
            return s, gg[1:]
        r = minimize(fun, f[1:], jac=True, method="L-BFGS-B", options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12))
        f = np.concatenate([[0.0], r.x])
        S, g, H, _l, _p = _dual(f, logn, u, w)
        method = "lbfgs"
        for n_it in range(n_it + 1, n_it + 60):
            gn = np.max(np.abs(g)) / ntot
            if gn < tol:
                break
            try:
                step = np.linalg.solve(H[1:, 1:] + 1e-14 * ntot * np.eye(K - 1), -g[1:])
            except np.linalg.LinAlgError:
                break
            fn = f + np.concatenate([[0.0], step])
            Sn, gnew, Hn, _l, _p = _dual(fn, logn, u, w)
            if Sn > S + 1e-9 * abs(S):
                break
            f, S, g, H = fn, Sn, gnew, Hn
        gn = np.max(np.abs(g)) / ntot
    ev = np.linalg.eigvalsh(H[1:, 1:]) if K > 1 else np.array([1.0])
    connected = bool(connected and ev.min() > 1e-9 * max(ev.max(), 1e-300))
    return f, SolverInfo(bool(gn < max(tol, 1e-9)), float(gn), n_it, connected, method)


# ---------------------------------------------------------------- WHAM
@dataclass
class WhamResult:
    p: np.ndarray             # unbiased probability per bin (sums to 1; 0 where no samples)
    f: np.ndarray             # window free energies (gauge f_0 = 0), p_b = h_b / sum_k N_k exp(f_k - u_kb)
    info: SolverInfo

    @property
    def free_energy(self):
        with np.errstate(divide="ignore"):
            F = np.where(self.p > 0, -np.log(np.where(self.p > 0, self.p, 1.0)), np.inf)
        return F - F[np.isfinite(F)].min()


def wham(counts, u, n_eff=None, f0=None, tol=1e-10):
    """Converged WHAM on histograms `counts[k, b]` with reduced bias `u[k, b]` (PROTOCOL C9).

    `n_eff[k]` (optional) rescales the counts of window k to that effective number of independent samples."""
    counts = np.asarray(counts, dtype=float)
    u = np.asarray(u, dtype=float)
    K, B = counts.shape
    if n_eff is not None:
        nk0 = counts.sum(axis=1)
        s = np.minimum(np.asarray(n_eff, float) / np.where(nk0 > 0, nk0, 1.0), 1.0)
        counts = counts * s[:, None]
    nk = counts.sum(axis=1)
    live = nk > 0
    h = counts.sum(axis=0)
    occ = h > 0
    if live.sum() < 1:
        raise ValueError("wham: no samples")
    idx = np.nonzero(live)[0]
    f_live, info = _solve_dual(np.log(nk[idx]), u[np.ix_(idx, np.nonzero(occ)[0])], h[occ],
                               None if f0 is None else np.asarray(f0, float)[idx], tol=tol)
    f = np.zeros(K)
    f[idx] = f_live
    a = np.log(nk[idx])[:, None] + f_live[:, None] - u[np.ix_(idx, np.arange(B))]
    lse = logsumexp(a, axis=0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        p = np.where(occ, h * np.exp(-lse), 0.0)
    p = np.nan_to_num(p, nan=0.0, posinf=0.0)
    p = p / p.sum()
    return WhamResult(p, f, info)


# ---------------------------------------------------------------- MBAR (sample level)
@dataclass
class MbarResult:
    f: np.ndarray             # reduced free energies of the K sampled states (gauge f_0 = 0)
    nk: np.ndarray
    log_denominator: np.ndarray   # ln sum_k N_k exp(f_k - u_kn), per sample
    weights: np.ndarray       # multiplicities of the samples
    info: SolverInfo
    u: np.ndarray

    def unbiased_weights(self):
        """Normalised weights of the samples in the UNBIASED ensemble (u = 0): w_n / D_n, normalised to 1."""
        w = self.weights * np.exp(-self.log_denominator)
        return w / w.sum()

    def overlap_matrix(self):
        """O_ij = sum_n N_j W_ni W_nj with W_ni = exp(f_i - u_in) / D_n (rows sum to 1)."""
        # n runs over individual samples; a sample with multiplicity w_n appears w_n times in the sums
        Wm = np.exp(self.f[:, None] - self.u - self.log_denominator[None, :])
        return (Wm * self.weights[None, :]) @ Wm.T * self.nk[None, :]

    def delta_f_to_unbiased(self):
        """Reduced free energy of the unbiased state relative to state 0: -ln sum_n w_n / D_n  (state u=0)."""
        return float(-np.log(np.sum(self.weights * np.exp(-self.log_denominator))))


def mbar(u_kn, n_k, weights=None, f0=None, tol=1e-10):
    """MBAR on samples (PROTOCOL C10).  u_kn: (K, n) reduced energies of every sample in every state; n_k: samples drawn
    from each state (sum = total number of samples counted with `weights`); weights: sample multiplicities."""
    u = np.asarray(u_kn, dtype=float)
    nk = np.asarray(n_k, dtype=float)
    n = u.shape[1]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    f, info = _solve_dual(np.log(nk), u, w, f0=f0, tol=tol, self_consistent_steps=30)
    lse = logsumexp(np.log(nk)[:, None] + f[:, None] - u, axis=0)
    return MbarResult(f, nk, lse, w, info, u)


def mbar_from_histograms(counts, u):
    """Collapse histograms (K, B) into weighted unique samples (bins with counts) and run MBAR."""
    counts = np.asarray(counts, float)
    h = counts.sum(axis=0)
    occ = np.nonzero(h > 0)[0]
    res = mbar(np.asarray(u, float)[:, occ], counts.sum(axis=1), weights=h[occ])
    return res, occ


def mbar_pmf(res, bin_index, n_bins):
    """Unbiased probability per bin from per-sample bin indices (length n of the MBAR sample axis)."""
    w = res.unbiased_weights()
    p = np.zeros(n_bins)
    np.add.at(p, np.asarray(bin_index, int), w)
    return p


# ---------------------------------------------------------------- delta-G and threshold robustness
def delta_g(p, q, q_fold):
    """-ln(P(q >= q_fold) / P(q < q_fold)) in kT, None if either side has no probability (PROTOCOL C11)."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    hi, lo = float(p[q >= q_fold].sum()), float(p[q < q_fold].sum())
    if hi <= 0.0 or lo <= 0.0:
        return None
    return -math.log(hi / lo)


def delta_g_scan(p, q, q_fold, offsets=(-2, 0, 2), max_range=2.0):
    """Delta-G at q_fold + offsets.  `robust` requires every value defined and range <= max_range (plan E6)."""
    vals = {float(o): delta_g(p, q, q_fold + o) for o in offsets}
    defined = [v for v in vals.values() if v is not None]
    rng = (max(defined) - min(defined)) if defined else None
    robust = bool(len(defined) == len(vals) and rng is not None and rng <= max_range)
    return dict(values={str(k): v for k, v in vals.items()}, range=rng, all_defined=len(defined) == len(vals), robust=robust)


# ---------------------------------------------------------------- Bayesian bootstrap over blocks
def block_histograms(bin_series, n_bins, tau=None):
    """Cut one window's bin-index series into blocks of ceil(2 tau) samples; return (block histograms, flags).

    Returns H (n_blocks, n_bins), block_length, ess_limited."""
    s = np.asarray(bin_series, int)
    n = s.size
    if tau is None:
        tau = tau_int(s.astype(float)).tau
    b = max(1, int(math.ceil(2.0 * tau)))
    limited = False
    if n // b < 10:
        b = max(1, n // 10)
        limited = True
    nb = max(n // b, 1)
    s = s[:nb * b].reshape(nb, b)
    H = np.zeros((nb, n_bins))
    for j in range(nb):
        H[j] = np.bincount(s[j], minlength=n_bins)[:n_bins]
    return H, b, limited


def bayesian_bootstrap_dg(block_hists, u, q, q_folds, n_boot=400, seed=0, f0=None):
    """Bayesian bootstrap (Rubin) of the delta-G values: Dirichlet(1) weights over the blocks of each window.

    block_hists: list (per window) of arrays (n_blocks_k, B).  q_folds: list of thresholds.  Returns per threshold the
    draws, the percentile interval [2.5, 97.5], its width, and the fraction of draws where delta-G was undefined."""
    rng = np.random.default_rng(seed)
    K = len(block_hists)
    B = block_hists[0].shape[1]
    base = np.array([h.sum(axis=0) for h in block_hists])
    ref = wham(base, u, f0=f0)
    f_prev = ref.f
    out = {float(qf): [] for qf in q_folds}
    undefined = {float(qf): 0 for qf in q_folds}
    for _ in range(n_boot):
        counts = np.zeros((K, B))
        for k, H in enumerate(block_hists):
            if H.shape[0] == 0:
                continue
            w = rng.dirichlet(np.ones(H.shape[0])) * H.shape[0]
            counts[k] = w @ H
        try:
            r = wham(counts, u, f0=f_prev)
        except Exception:
            continue
        if r.info.converged:
            f_prev = r.f
        for qf in q_folds:
            v = delta_g(r.p, q, qf)
            if v is None:
                undefined[float(qf)] += 1
            else:
                out[float(qf)].append(v)
    res = {}
    for qf in q_folds:
        d = np.array(out[float(qf)])
        if d.size >= 20:
            lo, hi = np.percentile(d, [2.5, 97.5])
            res[float(qf)] = dict(lo=float(lo), hi=float(hi), width=float(hi - lo), n_defined=int(d.size),
                                  frac_undefined=undefined[float(qf)] / n_boot, median=float(np.median(d)))
        else:
            res[float(qf)] = dict(lo=None, hi=None, width=None, n_defined=int(d.size),
                                  frac_undefined=undefined[float(qf)] / n_boot, median=None)
    return res


def profile_max_difference(p1, p2, mask):
    """max |F1 - F2| (kT) on `mask` bins after renormalising both profiles on the mask (PROTOCOL E5)."""
    p1 = np.asarray(p1, float)[mask]
    p2 = np.asarray(p2, float)[mask]
    ok = (p1 > 0) & (p2 > 0)
    if ok.sum() < 2 or (~ok).any():
        return float("inf") if (~ok).any() else float("nan")
    p1, p2 = p1 / p1.sum(), p2 / p2.sum()
    return float(np.max(np.abs(np.log(p1) - np.log(p2))))
