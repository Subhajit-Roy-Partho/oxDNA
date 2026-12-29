"""Count matrices, detailed-balance residual and a Chapman-Kolmogorov test (PROTOCOL C15, C17).

Only what DIAG needs for validation controls.  The MSM estimator (reversible MLE, implied timescales, adaptive
sampling) is the job of the MSM lane.
"""
from __future__ import annotations


import numpy as np
from scipy.stats import chi2 as chi2_dist


def count_matrix(dtraj, lag, n_states, sliding=True):
    """Transition counts C[i, j] at `lag` from one or several discrete trajectories."""
    trajs = [np.asarray(dtraj, int)] if np.ndim(dtraj[0]) == 0 else [np.asarray(t, int) for t in dtraj]
    C = np.zeros((n_states, n_states))
    for t in trajs:
        if t.size <= lag:
            continue
        a, b = t[:-lag], t[lag:]
        if not sliding:
            a, b = a[::lag], b[::lag]
        np.add.at(C, (a, b), 1.0)
    return C


def row_stochastic(C):
    s = C.sum(axis=1, keepdims=True)
    return np.where(s > 0, C / np.where(s > 0, s, 1.0), 0.0)


def detailed_balance_residual(C, p_flag=0.01):
    """Residual of a transition-count matrix with respect to detailed balance at stationarity (PROTOCOL C15).

    For a reversible stationary chain E[C_ij] = E[C_ji].  Returns chi2, dof, p-value, relative residual, largest |z|."""
    C = np.asarray(C, float)
    n = C.shape[0]
    iu = np.triu_indices(n, 1)
    a, b = C[iu], C[(iu[1], iu[0])]
    tot = a + b
    used = tot > 0
    chi2 = float(np.sum((a[used] - b[used]) ** 2 / tot[used]))
    dof = int(used.sum())
    pval = float(chi2_dist.sf(chi2, dof)) if dof > 0 else float("nan")
    rel = float(np.abs(a - b).sum() / tot.sum()) if tot.sum() > 0 else float("nan")
    zmax = float(np.max(np.abs(a[used] - b[used]) / np.sqrt(tot[used]))) if dof else float("nan")
    return dict(chi2=chi2, dof=dof, pvalue=pval, relative_residual=rel, max_abs_z=zmax,
                violated=bool(dof > 0 and pval < p_flag))


def stationary_distribution(T):
    w, v = np.linalg.eig(np.asarray(T, float).T)
    i = int(np.argmin(np.abs(w - 1.0)))
    p = np.real(v[:, i])
    return p / p.sum()


def chapman_kolmogorov(dtraj, lag, n_states, ks=(2, 3, 4), z_max=4.0, min_count=20):
    """Chapman-Kolmogorov test: T(k lag) estimated directly against T(lag)^k (PROTOCOL C17).

    z of an entry = (T_direct - T_pred) / sqrt(T_direct (1 - T_direct) / n_row) for rows with >= min_count transitions."""
    T1 = row_stochastic(count_matrix(dtraj, lag, n_states))
    out = {}
    worst = 0.0
    for k in ks:
        Ck = count_matrix(dtraj, k * lag, n_states)
        Tk = row_stochastic(Ck)
        Tp = np.linalg.matrix_power(T1, k)
        n_row = Ck.sum(axis=1)
        zz = np.zeros_like(Tk)
        for i in range(n_states):
            if n_row[i] >= min_count:
                var = np.maximum(Tp[i] * (1 - Tp[i]), 1e-12) / n_row[i]
                zz[i] = (Tk[i] - Tp[i]) / np.sqrt(var)
        m = float(np.max(np.abs(zz)))
        out[k] = dict(max_abs_z=m, max_abs_diff=float(np.max(np.abs(Tk - Tp))))
        worst = max(worst, m)
    return dict(per_k=out, max_abs_z=worst, passed=bool(worst <= z_max))
