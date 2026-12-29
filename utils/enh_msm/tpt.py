"""Transition path theory for a discrete Markov chain with two chosen sets (Metzner et al. 2009;
Noe et al. 2009) and mean first passage times.

All functions take the transition matrix ``t`` at lag tau (rows sum to 1), its stationary
distribution ``pi`` and index arrays ``a`` (source) and ``b`` (target) on the SAME index space as
``t`` (use ``MSM.active_set`` to map original state labels, e.g. ``np.searchsorted``).
Times are returned in units of the lag time ``lag_time`` (default 1).
"""
from __future__ import annotations

import numpy as np


def _check(t, a, b):
    n = len(t)
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if len(np.intersect1d(a, b)):
        raise ValueError("sets A and B overlap")
    if len(a) == 0 or len(b) == 0:
        raise ValueError("empty set")
    if a.max() >= n or b.max() >= n or a.min() < 0 or b.min() < 0:
        raise ValueError("set index out of range")
    return a, b


def committors(t: np.ndarray, a, b, pi: np.ndarray | None = None):
    """Forward and backward committors (q+, q-) of A -> B.

    q+_i = probability to hit B before A starting from i; q-_i = probability that the chain
    came from A rather than B.  Without ``pi`` the chain is assumed reversible (q- = 1 - q+);
    with ``pi`` the time-reversed chain is used.
    """
    a, b = _check(t, a, b)
    n = len(t)

    def solve(tm, src, dst):
        q = np.zeros(n)
        q[dst] = 1.0
        inter = np.setdiff1d(np.arange(n), np.concatenate([src, dst]))
        if len(inter):
            lhs = np.eye(len(inter)) - tm[np.ix_(inter, inter)]
            rhs = tm[np.ix_(inter, dst)].sum(axis=1)
            q[inter] = np.linalg.solve(lhs, rhs)
        return q

    qp = solve(t, a, b)
    if pi is None:
        return qp, 1.0 - qp
    trev = (pi[None, :] * t.T) / pi[:, None]
    qm = solve(trev, b, a)  # probability (reversed chain) to hit A before B
    return qp, qm


def mfpt_to_set(t: np.ndarray, b, lag_time: float = 1.0) -> np.ndarray:
    """Expected first passage time from every state to set B: (I - T_nn) m = lag * 1 on the
    states outside B; zero inside B.  The chain must reach B from every state (irreducible)."""
    b = np.asarray(b, dtype=int)
    n = len(t)
    out = np.setdiff1d(np.arange(n), b)
    m = np.zeros(n)
    if len(out):
        m[out] = np.linalg.solve(np.eye(len(out)) - t[np.ix_(out, out)], lag_time * np.ones(len(out)))
    return m


def tpt_rates(t: np.ndarray, pi: np.ndarray, a, b, lag_time: float = 1.0) -> dict:
    """Reactive flux, rate and mean first passage time A -> B.

    ``flux`` = net reactive flux leaving A; ``k_ab = flux / (lag * sum_i pi_i q-_i)``;
    ``mfpt_tpt = 1 / k_ab`` and ``mfpt_hit`` = stationary-in-A weighted mean hitting time of B
    (the quantity a direct simulation measures; the two agree for a two-state-like system).
    Also returns q+, q-, and the equilibrium populations of A, B.
    """
    a, b = _check(t, a, b)
    qp, qm = committors(t, a, b, pi)
    f = pi[:, None] * qm[:, None] * t * qp[None, :]
    np.fill_diagonal(f, 0.0)
    net = np.maximum(f - f.T, 0.0)
    in_a = np.zeros(len(t), bool)
    in_a[a] = True
    flux = float(net[np.ix_(in_a, ~in_a)].sum())
    mass = float((pi * qm).sum())
    k = flux / (lag_time * mass) if mass > 0 else np.nan
    m = mfpt_to_set(t, b, lag_time)
    wa = pi[a] / pi[a].sum()
    return dict(flux=flux, k_ab=k, mfpt_tpt=(1.0 / k if np.isfinite(k) and k > 0 else np.inf),
                mfpt_hit=float(wa @ m[a]), q_plus=qp, q_minus=qm, net_flux=net,
                pi_a=float(pi[a].sum()), pi_b=float(pi[b].sum()))
