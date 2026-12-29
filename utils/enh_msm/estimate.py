"""Maximum-likelihood transition matrices and the MSM object."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .counts import count_matrix, largest_connected_set, n_states_of


def estimate_nonreversible(c: np.ndarray) -> np.ndarray:
    """Row-normalised counts.  Rows without counts raise (restrict to a connected set first)."""
    r = c.sum(axis=1)
    if np.any(r <= 0):
        raise ValueError("a state has no outgoing counts; restrict to the connected set")
    return c / r[:, None]


def estimate_reversible(c: np.ndarray, maxiter: int = 200000, tol: float = 1e-11,
                        return_info: bool = False, accelerate: bool = True):
    """Reversible maximum-likelihood transition matrix (Bowman et al. 2009, Prinz et al. 2011).

    Fixed-point iteration x_ij <- (c_ij + c_ji) / (c_i / x_i + c_j / x_j) with
    c_i = sum_j c_ij and x_i = sum_j x_ij; T_ij = x_ij / x_i and pi_i = x_i / sum x.
    ``c`` must be the count matrix of one strongly connected set.

    The plain iteration converges linearly with a rate that approaches 1 for metastable data
    (tens of thousands of sweeps for 100 states).  ``accelerate=True`` (default) wraps it in SQUAREM
    (Varadhan and Roland 2008): two map evaluations give a squared extrapolation, a third one
    stabilises it, and the plain step is used whenever the extrapolation lowers the likelihood.
    Both reach the same maximum; the accelerated one needs about 100 times fewer map evaluations
    (measured: 321 versus 45074 for 100 states, tol 1e-11) and its result is closer to the
    true optimum than the plain iteration stopped at the same tolerance.  ``maxiter`` counts map evaluations.
    """
    c = np.asarray(c, dtype=float)
    ci = c.sum(axis=1)
    if np.any(ci <= 0):
        raise ValueError("a state has no outgoing counts; restrict to the connected set")
    cs = c + c.T
    nz = cs > 0
    pos = c > 0

    def g(x):
        a = ci / x.sum(axis=1)
        xn = np.where(nz, cs / np.where(nz, a[:, None] + a[None, :], 1.0), 0.0)
        return xn / xn.sum()

    def t_of(x):
        return x / x.sum(axis=1)[:, None]

    def loglik(x):
        return float((c[pos] * np.log(t_of(x)[pos])).sum())

    x = cs / cs.sum()
    t_old = t_of(x)
    nev = 0
    delta = np.inf
    while nev < maxiter:
        if accelerate:
            x1 = g(x)
            x2 = g(x1)
            nev += 2
            r = x1 - x
            v = x2 - x1 - r
            vv = float((v * v).sum())
            if vv <= 0.0:
                x_new = x2
            else:
                alpha = min(-np.sqrt(float((r * r).sum()) / vv), -1.0)
                x_new = np.where(nz, np.maximum(x - 2 * alpha * r + alpha * alpha * v, 1e-300), 0.0)
                x_new /= x_new.sum()
                x_new = g(x_new)
                nev += 1
                if loglik(x_new) < loglik(x2) - 1e-12:
                    x_new = x2
        else:
            x_new = g(x)
            nev += 1
        t_new = t_of(x_new)
        delta = float(np.abs(t_new - t_old).max())
        t_old, x = t_new, x_new
        if delta < tol:
            break
    pi = x.sum(axis=1)
    pi /= pi.sum()
    if return_info:
        return t_old, pi, {"iterations": nev, "delta": delta, "converged": delta < tol}
    return t_old, pi


def stationary_distribution(t: np.ndarray) -> np.ndarray:
    """Left eigenvector of T for eigenvalue 1 (normalised, non-negative)."""
    w, v = np.linalg.eig(t.T)
    i = int(np.argmin(np.abs(w - 1.0)))
    p = np.real(v[:, i])
    p = np.abs(p) if np.all(p <= 0) else p
    p = np.where(p < 0, 0.0, p)
    return p / p.sum()


def eigen(t: np.ndarray, pi: np.ndarray | None = None, reversible: bool = True, k: int | None = None):
    """Eigenvalues (descending in modulus) and right eigenvectors of T.

    Reversible case: symmetrised matrix + ``eigh`` (real, stable).  Eigenvectors are
    normalised to <psi_i, psi_j>_pi = delta_ij.
    """
    n = len(t)
    if reversible:
        if pi is None:
            pi = stationary_distribution(t)
        s = np.sqrt(pi)
        sym = (s[:, None] * t) / s[None, :]
        sym = 0.5 * (sym + sym.T)
        w, v = np.linalg.eigh(sym)
        o = np.argsort(w)[::-1]
        w, v = w[o], v[:, o]
        r = v / s[:, None]
    else:
        w, r = np.linalg.eig(t)
        o = np.argsort(-np.abs(w))
        w, r = np.real(w[o]), np.real(r[:, o])
    if k is not None:
        w, r = w[:k], r[:, :k]
    return w, r


def timescales_from_eigenvalues(w: np.ndarray, lag_time: float) -> np.ndarray:
    """t_i = -lag / ln|lambda_i|; inf for |lambda| >= 1, nan for lambda <= 0."""
    w = np.asarray(w, dtype=float)
    out = np.full(w.shape, np.nan)
    pos = w > 0
    with np.errstate(divide="ignore"):
        out[pos] = np.where(w[pos] >= 1.0, np.inf, -lag_time / np.log(np.where(w[pos] < 1.0, w[pos], 0.5)))
    return out


@dataclass
class MSM:
    """A Markov state model on the active (largest strongly connected) set.

    Attributes
    ----------
    transition_matrix : (m, m) row-stochastic matrix at ``lag`` frames
    pi : (m,) stationary distribution of the active set
    active_set : (m,) original state indices of the active set
    n_states : number of states in the full discretisation
    lag : lag in frames;  dt : time per frame (physical units, default 1)
    count_matrix : full (n_states, n_states) count matrix
    """
    transition_matrix: np.ndarray
    pi: np.ndarray
    active_set: np.ndarray
    n_states: int
    lag: int
    dt: float = 1.0
    reversible: bool = True
    count_matrix: np.ndarray = field(default=None, repr=False)
    info: dict = field(default_factory=dict)

    @property
    def lag_time(self) -> float:
        return self.lag * self.dt

    @classmethod
    def from_counts(cls, c: np.ndarray, lag: int, dt: float = 1.0, reversible: bool = True,
                    active_set: np.ndarray | None = None) -> "MSM":
        n = len(c)
        act = np.sort(largest_connected_set(c)) if active_set is None else np.asarray(active_set)
        sub = c[np.ix_(act, act)]
        if reversible:
            t, pi, info = estimate_reversible(sub, return_info=True)
        else:
            t = estimate_nonreversible(sub)
            pi, info = stationary_distribution(t), {}
        return cls(t, pi, act, n, lag, dt, reversible, c, info)

    @classmethod
    def estimate(cls, dtrajs, lag: int, dt: float = 1.0, reversible: bool = True, sliding: bool = True,
                 n_states: int | None = None) -> "MSM":
        n = n_states if n_states is not None else n_states_of(dtrajs)
        c = count_matrix(dtrajs, lag, n, sliding)
        return cls.from_counts(c, lag, dt, reversible)

    def eigenvalues(self, k: int | None = None) -> np.ndarray:
        return eigen(self.transition_matrix, self.pi, self.reversible, k)[0]

    def timescales(self, k: int | None = None) -> np.ndarray:
        """Implied timescales (skipping the stationary eigenvalue 1), in physical time units."""
        w = self.eigenvalues(None if k is None else k + 1)[1:]
        return timescales_from_eigenvalues(w, self.lag_time)

    def pi_full(self) -> np.ndarray:
        p = np.zeros(self.n_states)
        p[self.active_set] = self.pi
        return p

    def active_fraction(self) -> float:
        """Fraction of all counts that lie in the active set."""
        c = self.count_matrix
        return float(c[np.ix_(self.active_set, self.active_set)].sum() / max(c.sum(), 1.0))
