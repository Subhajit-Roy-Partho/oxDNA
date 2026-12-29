"""Committor diagnostics from shooting results (PROTOCOL_diag.md C16).

Input of every function: `k[j]` successes (reached B first) out of `n[j]` shots from configuration j.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist


def committor_estimates(k, n):
    k = np.asarray(k, float)
    n = np.broadcast_to(np.asarray(n, float), k.shape)
    return k / n, n


def excess_variance(k, n):
    """Variance of the TRUE committor among the configurations: var(pB_hat) - mean(pB_hat (1 - pB_hat) / (n - 1))."""
    pb, n = committor_estimates(k, n)
    noise = np.mean(pb * (1 - pb) / np.maximum(n - 1, 1))
    return float(pb.var(ddof=1) - noise) if pb.size > 1 else float("nan")


def ts_slice_test(k, n, mean_tol=0.1, var_max=0.04, min_shots=50):
    """Shooting from a putative transition-state isosurface: a good coordinate gives a committor distribution peaked
    at 1/2 (mean within 0.5 +- mean_tol, noise-corrected variance of the true committor <= var_max)."""
    pb, nn = committor_estimates(k, n)
    mean = float(pb.mean())
    var = excess_variance(k, n)
    shots_ok = bool(np.all(nn >= min_shots))
    ok = bool(abs(mean - 0.5) <= mean_tol and var <= var_max and shots_ok)
    return dict(mode="ts_slice", mean=mean, true_variance=var, min_shots=int(nn.min()), shots_ok=shots_ok,
                n_configs=int(pb.size), adequate=ok,
                fraction_extreme=float(np.mean((pb < 0.1) | (pb > 0.9))))


def flatness_test(k, n, n_bins=5, p_min=0.01, min_shots=50):
    """Configurations from the transition-path (or barrier-wide) ensemble: for a good coordinate pB is flat.
    Chi-square test of the pB_hat histogram against the uniform law."""
    pb, nn = committor_estimates(k, n)
    # bin from the integer counts, floor(k n_bins / n), so that exact multiples of the bin width (k/n = 0.6) fall in the bin
    # they belong to whatever the rounding of the edges; the last bin is closed on the right
    kk = np.asarray(k, float)
    b = np.minimum(np.floor(kk * n_bins / nn), n_bins - 1).astype(int)
    h = np.bincount(b, minlength=n_bins).astype(float)
    exp = pb.size / n_bins
    chi2 = float(np.sum((h - exp) ** 2 / exp))
    p = float(chi2_dist.sf(chi2, n_bins - 1))
    shots_ok = bool(np.all(nn >= min_shots))
    return dict(mode="flat", histogram=h.tolist(), chi2=chi2, pvalue=p, min_shots=int(nn.min()), shots_ok=shots_ok,
                n_configs=int(pb.size), adequate=bool(p >= p_min and shots_ok))


def _neg_loglik(a, Q, k, n):
    eta = a[0] + Q @ a[1:] if Q.shape[1] else np.full(k.shape, a[0])
    p = 0.5 * (1.0 + np.tanh(eta))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -float(np.sum(k * np.log(p) + (n - k) * np.log1p(-p)))


def fit_committor_model(Q, k, n):
    """ML fit of pB = (1 + tanh(a0 + sum_i a_i q_i)) / 2 (Peters-Trout form); returns (params, -lnL)."""
    Q = np.asarray(Q, float).reshape(len(k), -1)
    Q = (Q - Q.mean(0)) / np.where(Q.std(0) > 0, Q.std(0), 1.0) if Q.size else Q
    k = np.asarray(k, float)
    n = np.broadcast_to(np.asarray(n, float), k.shape)
    best = None
    rng = np.random.default_rng(0)
    for trial in range(4):
        a0 = np.zeros(1 + Q.shape[1]) if trial == 0 else rng.normal(size=1 + Q.shape[1])
        r = minimize(_neg_loglik, a0, args=(Q, k, n), method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


def bic_screening(candidates, k, n, max_size=3, names=None, delta_bic_min=10.0):
    """BIC screening of candidate coordinates (PROTOCOL C16c).

    candidates: array (n_configs, n_cv) of coordinate values at the shooting configurations.  All subsets up to
    `max_size` are fitted; BIC = 2 (-lnL) + m ln(total shots).  Returns the table, the best model and the
    improvement over the intercept-only model."""
    C = np.asarray(candidates, float)
    n_cv = C.shape[1]
    names = list(names) if names is not None else ["cv%d" % i for i in range(n_cv)]
    k = np.asarray(k, float)
    n = np.broadcast_to(np.asarray(n, float), k.shape)
    n_total = float(n.sum())
    rows = []
    for size in range(0, min(max_size, n_cv) + 1):
        for sub in itertools.combinations(range(n_cv), size):
            _a, nll = fit_committor_model(C[:, list(sub)], k, n)
            m = 1 + size
            rows.append(dict(subset=[names[i] for i in sub], n_params=m, neg_loglik=nll, bic=2 * nll + m * math.log(n_total)))
    rows.sort(key=lambda r: r["bic"])
    null = next(r for r in rows if not r["subset"])
    best = rows[0]
    return dict(table=rows, best=best, null_bic=null["bic"], delta_bic_vs_null=null["bic"] - best["bic"],
                informative=bool(null["bic"] - best["bic"] >= delta_bic_min and best["subset"]))


def coordinate_adequate(used, screening):
    """True when every coordinate in `used` is in the best-BIC model and the best model beats the null by Delta BIC >= 10."""
    return bool(screening["informative"] and set(used) <= set(screening["best"]["subset"]))
