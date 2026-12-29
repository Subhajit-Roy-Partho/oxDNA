"""
Analysis of (replica-exchange) umbrella-sampling data: WHAM, MBAR, overlap matrix, statistical inefficiency, bootstrap,
standard-state correction. numpy/scipy only (no pymbar). Self-contained minimal version; when the DIAG lane module
(enh/diagnostics) is available its estimators can be used in addition (see analyze_umbrex.py).

Conventions: samples are pooled per window k (the *window the CV was sampled in*, which is what a swap of parameters
produces); u_kn = beta * U_k(s_n) is the reduced bias of sample n in window state k; all free energies are in kT.
"""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


# ---------------------------------------------------------------------------------------------------------------
# time-series statistics
# ---------------------------------------------------------------------------------------------------------------
def integrated_autocorr_time(x, c=5.0, max_lag=None):
    """Sokal automatic-window estimate of tau_int (in samples; tau_int = 1/2 + sum rho, i.e. 0.5 for white noise)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8:
        return 0.5
    x = x - x.mean()
    var = np.dot(x, x) / n
    if var <= 0.0:
        return float(n)  # constant series: no information
    m = n if max_lag is None else min(max_lag, n)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:m] / (np.arange(n, n - m, -1) * var)
    tau = 0.5
    for t in range(1, m):
        tau += acf[t]
        if t >= c * tau:
            break
    return max(tau, 0.5)


def statistical_inefficiency(x):
    return 2.0 * integrated_autocorr_time(x)


def effective_sample_size(x):
    x = np.asarray(x)
    return x.size / statistical_inefficiency(x)


def subsample_indices(x, g=None):
    """Indices of an (approximately) uncorrelated subsample, spacing = statistical inefficiency."""
    n = len(x)
    g = statistical_inefficiency(x) if g is None else g
    step = max(int(math.ceil(g)), 1)
    return np.arange(0, n, step)


# ---------------------------------------------------------------------------------------------------------------
# MBAR
# ---------------------------------------------------------------------------------------------------------------
def mbar_solve(u_kn, N_k, f0=None, tol=1e-10):
    """
    Solve the MBAR equations for the reduced free energies f_k (f_0 = 0). u_kn has shape (K, N) with the reduced energy of
    every pooled sample n in every window state k; N_k the number of samples drawn from each window.
    Minimises the convex dual J(f) = sum_n log sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k (L-BFGS, analytic gradient).
    """
    u_kn = np.asarray(u_kn, dtype=float)
    N_k = np.asarray(N_k, dtype=float)
    K, N = u_kn.shape
    logN = np.log(np.where(N_k > 0, N_k, 1.0))
    active = N_k > 0

    def fun(g):
        f = np.zeros(K)
        f[1:] = g
        a = logN[:, None] + f[:, None] - u_kn
        a[~active, :] = -np.inf
        lse = logsumexp(a, axis=0)
        J = lse.sum() - np.dot(N_k, f)
        p = np.exp(a - lse[None, :])
        grad = p.sum(axis=1) - N_k
        return J, grad[1:]

    g0 = np.zeros(K - 1) if f0 is None else np.asarray(f0, dtype=float)[1:] - float(np.asarray(f0)[0])
    res = minimize(fun, g0, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-15, "gtol": tol})
    f = np.zeros(K)
    f[1:] = res.x
    a = logN[:, None] + f[:, None] - u_kn
    a[~active, :] = -np.inf
    log_denom = logsumexp(a, axis=0)  # log sum_k N_k exp(f_k - u_kn)
    return f, log_denom, res


def mbar_weights(log_denom):
    """Normalised unbiased weights w_n = (1/denominator_n) / sum 1/denominator."""
    lw = -log_denom
    lw -= logsumexp(lw)
    return np.exp(lw)


def overlap(u_kn, N_k, f, log_denom):
    """Overlap matrix O = W^T diag(N_k) W with W_nk = exp(f_k - u_kn)/denominator_n (Shirts-Chodera; rows of O sum to 1)."""
    N_k = np.asarray(N_k, dtype=float)
    W = np.exp(f[:, None] - u_kn - log_denom[None, :]).T  # N x K; sum_k N_k W_nk = 1
    return W.T @ (W * N_k[None, :])


def pmf_from_weights(s, w, edges):
    """Weighted histogram -> PMF in kT up to a constant. Returns (centres, F, probability, counts_weighted)."""
    p, _ = np.histogram(s, bins=edges, weights=w)
    centres = 0.5 * (edges[1:] + edges[:-1])
    with np.errstate(divide="ignore"):
        F = -np.log(p)
    return centres, F, p


def pool_windows(windows, window_idx, s, phase=None, discard=0, thin=True, series_by_window=None):
    """
    Pool the samples of all windows into (s_n, k_n). `series_by_window[k]` is the time-ordered CV series of window k.
    Optionally discards the first `discard` samples of each window and thins by the statistical inefficiency.
    """
    S, Kn, Nk = [], [], []
    for k, x in enumerate(series_by_window):
        x = np.asarray(x, dtype=float)[int(discard):]
        if x.size == 0:
            Nk.append(0)
            continue
        if thin:
            x = x[subsample_indices(x)]
        S.append(x)
        Kn.append(np.full(x.size, k))
        Nk.append(x.size)
    return np.concatenate(S), np.concatenate(Kn), np.array(Nk)


def reduced_bias(windows, s):
    """u_kn for all windows k and samples s (shape K x N)."""
    s = np.asarray(s, dtype=float)
    return windows.beta * 0.5 * windows.stiffs[:, None] * (s[None, :] - windows.centers[:, None]) ** 2


def mbar_pmf(windows, series_by_window, edges, discard=0, thin=True):
    """MBAR PMF along s from per-window series. Returns dict with centres, F (kT, min=0), f_k, overlap, N_k, samples."""
    s, kn, Nk = pool_windows(windows, None, None, discard=discard, thin=thin, series_by_window=series_by_window)
    u = reduced_bias(windows, s)
    f, ld, res = mbar_solve(u, Nk)
    w = mbar_weights(ld)
    c, F, p = pmf_from_weights(s, w, edges)
    F = F - np.nanmin(F[np.isfinite(F)])
    return {"centres": c, "F": F, "p": p, "f_k": f, "overlap": overlap(u, Nk, f, ld), "N_k": Nk, "s": s, "w": w, "success": bool(res.success)}


# ---------------------------------------------------------------------------------------------------------------
# WHAM (histogram form)
# ---------------------------------------------------------------------------------------------------------------
def wham_pmf(windows, series_by_window, edges, discard=0, thin=True, tol=1e-9):
    """
    WHAM on bins (the bias is evaluated at the bin centres), solved as the convex dual by L-BFGS (the classic self-consistent iteration converges
    too slowly for 16 weakly overlapping windows and stops far from the solution). Returns a dict like mbar_pmf.
    """
    s, kn, Nk = pool_windows(windows, None, None, discard=discard, thin=thin, series_by_window=series_by_window)
    centres = 0.5 * (edges[1:] + edges[:-1])
    K = len(windows)
    n_kl = np.zeros((K, centres.size))
    for k in range(K):
        n_kl[k], _ = np.histogram(s[kn == k], bins=edges)
    c_l = n_kl.sum(axis=0)
    used = c_l > 0
    ub = windows.beta * 0.5 * windows.stiffs[:, None] * (centres[None, :] - windows.centers[:, None]) ** 2  # K x L
    logN = np.log(np.where(Nk > 0, Nk, 1.0))
    active = Nk > 0

    def fun(g):
        f = np.zeros(K)
        f[1:] = g
        a = logN[:, None] + f[:, None] - ub[:, used]
        a[~active, :] = -np.inf
        lse = logsumexp(a, axis=0)
        J = np.dot(c_l[used], lse) - np.dot(Nk, f)
        p = np.exp(a - lse[None, :])
        grad = (p * c_l[used][None, :]).sum(axis=1) - Nk
        return J, grad[1:]

    res = minimize(fun, np.zeros(K - 1), jac=True, method="L-BFGS-B", options={"maxiter": 50000, "ftol": 1e-15, "gtol": tol})
    f = np.zeros(K)
    f[1:] = res.x
    a = logN[:, None] + f[:, None] - ub
    a[~active, :] = -np.inf
    den = logsumexp(a, axis=0)
    with np.errstate(divide="ignore"):
        p = np.where(c_l > 0, c_l * np.exp(-den), 0.0)
    p = p / p.sum()
    with np.errstate(divide="ignore"):
        F = -np.log(p)
    F = F - np.nanmin(F[np.isfinite(F)])
    return {"centres": centres, "F": F, "p": p, "f_k": f, "N_k": Nk, "success": bool(res.success)}


# ---------------------------------------------------------------------------------------------------------------
# bootstrap (block bootstrap of every window series) and reweighted expectations
# ---------------------------------------------------------------------------------------------------------------
def block_bootstrap_series(x, rng, block=None):
    x = np.asarray(x, dtype=float)
    n = x.size
    if block is None:
        block = max(int(math.ceil(4 * integrated_autocorr_time(x))), 1)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), nb)
    return np.concatenate([x[s0:s0 + block] for s0 in starts])[:n]


def bootstrap_pmf(windows, series_by_window, edges, n_boot=50, seed=0, discard=0, method="mbar"):
    """Bootstrap standard error of the PMF (resampling blocks inside each window, no thinning: the block length handles correlation)."""
    rng = np.random.default_rng(seed)
    fn = mbar_pmf if method == "mbar" else wham_pmf
    Fs = []
    for _ in range(n_boot):
        ser = [block_bootstrap_series(np.asarray(x)[int(discard):], rng) if len(x) > discard else np.asarray([]) for x in series_by_window]
        # thin to ~independent samples of the resampled series to keep the MBAR size modest
        res = fn(windows, ser, edges, discard=0, thin=True)
        Fs.append(res["F"])
    Fs = np.array(Fs)
    return np.nanstd(Fs, axis=0, ddof=1), Fs


def reweighted_mean(w, s, values, edges):
    """Weighted mean of an observable `values` (e.g. a stem count recorded with each sample) in the CV bins `edges`."""
    num, _ = np.histogram(s, bins=edges, weights=w * values)
    den, _ = np.histogram(s, bins=edges, weights=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


# ---------------------------------------------------------------------------------------------------------------
# standard state
# ---------------------------------------------------------------------------------------------------------------
SU_NM = 0.8518  # one simulation length unit in nm
V0_SU3 = 1.66054 / SU_NM ** 3  # volume per molecule at 1 M in su^3 (1660.54 A^3 = 1.66054 nm^3)


def radial_free_energy_to_w(r, F):
    """Remove the r^2 Jacobian of a histogram PMF F(r) = -ln P(r) measured along a distance: P(r) ~ r^2 exp(-W) so W(r) = F(r) + 2 ln r."""
    return np.asarray(F) + 2.0 * np.log(np.asarray(r))


def binding_free_energy(r, F, r_bound, box_L, r_ref_levels=3):
    """
    Standard-state association free energy from a radial PMF F(r) (kT), r in su, of the distance between two reference
    particles, in a cubic periodic box of side box_L (su).

    Bound region: r <= r_bound. Unbound region: r_bound < r <= r_max (r_max = last sampled r, integrated numerically) plus the
    remaining box volume (box_L^3 - 4/3 pi r_max^3) with the free value of W (taken as the mean of the last `r_ref_levels`
    bins, where W should be flat). Returns a dict with
        dG_box   = -ln(Z_b / Z_u)           association free energy for one pair in the box (effective concentration 1/V_box)
        dG_std   = -ln(Z_b V_box / (Z_u V0))  at the standard concentration of 1 M  (V0 = 2.69 su^3)
        correction = dG_std - dG_box = -ln(V_box/V0)
    in kT. The caller reports both; W is shifted so that it is 0 at the free value.
    """
    r = np.asarray(r, dtype=float)
    W = radial_free_energy_to_w(r, F)
    W_free = float(np.mean(W[-r_ref_levels:]))
    W = W - W_free
    dr = np.gradient(r)
    # W is the potential of mean force with the 4 pi r^2 Jacobian removed, so the partition integrand is exp(-W) 4 pi r^2
    Wj = np.exp(-W) * 4.0 * np.pi * r ** 2
    bound = r <= r_bound
    Zb = float(np.sum(Wj[bound] * dr[bound]))
    r_max = float(r[-1] + 0.5 * dr[-1])
    Zu_samples = float(np.sum(Wj[~bound] * dr[~bound]))
    V_box = box_L ** 3
    Zu_rest = V_box - 4.0 / 3.0 * math.pi * r_max ** 3
    if r_max > 0.5 * box_L + 1e-9:
        raise ValueError("r_max = %.3f exceeds L/2 = %.3f: the sampled shells are cut by the box faces, the closed-form tail is invalid" % (r_max, 0.5 * box_L))
    Zu = Zu_samples + Zu_rest
    dG_box = -math.log(Zb / Zu)
    dG_std = -math.log(Zb * V_box / (Zu * V0_SU3))
    return {"dG_box": dG_box, "dG_std": dG_std, "correction": dG_std - dG_box, "Zb": Zb, "Zu": Zu, "V_box": V_box, "V0": V0_SU3, "r_max": r_max}


def binding_from_states(r, w, bound, box_L, r_max, r_tail=3.0):
    """
    Standard-state association free energy from MBAR-weighted samples and a structure-defined bound state (not a distance cut).
    r: restrained distance of the samples, w: normalised MBAR weights, bound: boolean state of every sample (from monitors).
    Samples with r > r_max are dropped; beyond r_max the pair is free: its density per volume is taken from the probability in [r_max - r_tail, r_max]
    (which must be flat there, see `tail_flatness`) and multiplied by the box volume outside the sphere of radius r_max (r_max <= L/2 required).
        dG_box = -ln(P_b / (P_u + P_tail)),    dG_std = dG_box - ln(V_box / V0)       [kT]
    """
    r = np.asarray(r)
    w = np.asarray(w, dtype=float)
    bound = np.asarray(bound, dtype=bool)
    if r_max > 0.5 * box_L + 1e-9:
        raise ValueError("r_max exceeds L/2")
    keep = r <= r_max
    w = w[keep] / w[keep].sum()
    r, bound = r[keep], bound[keep]
    Pb = float(w[bound].sum())
    Pu = float(w[~bound].sum())
    shell = (r >= r_max - r_tail)
    vol = 4.0 / 3.0 * math.pi * (r_max ** 3 - (r_max - r_tail) ** 3)
    rho = float(w[shell & ~bound].sum()) / vol
    Ptail = rho * (box_L ** 3 - 4.0 / 3.0 * math.pi * r_max ** 3)
    if Pu + Ptail <= 0.0:
        return {"dG_box": float("-inf"), "dG_std": float("-inf"), "P_bound": Pb, "P_unbound_sampled": Pu, "P_tail": Ptail, "bound_fraction_in_sampled_range": 1.0}
    if Pb <= 0.0:
        return {"dG_box": float("inf"), "dG_std": float("inf"), "P_bound": 0.0, "P_unbound_sampled": Pu, "P_tail": Ptail}
    dG_box = -math.log(Pb / (Pu + Ptail))
    V = box_L ** 3
    return {"dG_box": dG_box, "dG_std": dG_box - math.log(V / V0_SU3), "correction": -math.log(V / V0_SU3), "P_bound": Pb, "P_unbound_sampled": Pu, "P_tail": Ptail,
            "bound_fraction_in_sampled_range": Pb / (Pb + Pu)}


def tail_flatness(r, w, r_max, r_tail=3.0, nbins=3):
    """Radial density per volume in `nbins` shells of [r_max - r_tail, r_max]: flat (ratio of max to min near 1) means the pair no longer feels the other molecule."""
    edges = np.linspace(r_max - r_tail, r_max, nbins + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        out.append(float(np.asarray(w)[m].sum()) / (4.0 / 3.0 * math.pi * (b ** 3 - a ** 3)))
    return out


def folding_from_states(w, bound):
    """Unimolecular folding free energy -ln(P_folded / P_unfolded) from MBAR weights (no volume or standard-state term: both states are one molecule)."""
    w = np.asarray(w, dtype=float)
    bound = np.asarray(bound, dtype=bool)
    Pb = float(w[bound].sum() / w.sum())
    Pu = 1.0 - Pb
    dG = float("inf") if Pb <= 0 else (float("-inf") if Pu <= 0 else -math.log(Pb / Pu))
    return {"dG_box": dG, "dG_std": dG, "P_bound": Pb, "P_unbound_sampled": Pu, "P_tail": 0.0, "bound_fraction_in_sampled_range": Pb}
