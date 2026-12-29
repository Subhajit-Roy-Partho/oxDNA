"""Count matrices and connectivity of discrete trajectories."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _as_list(dtrajs):
    if isinstance(dtrajs, np.ndarray) and dtrajs.ndim == 1:
        return [dtrajs]
    return [np.asarray(d) for d in dtrajs]


def n_states_of(dtrajs) -> int:
    return int(max((d.max() for d in _as_list(dtrajs) if len(d)), default=-1)) + 1


def state_counts(dtrajs, n_states: int | None = None) -> np.ndarray:
    """Number of frames in each state (negative labels = unassigned are ignored)."""
    ds = _as_list(dtrajs)
    n = n_states if n_states is not None else n_states_of(ds)
    c = np.zeros(n, dtype=np.int64)
    for d in ds:
        d = d[d >= 0]
        c += np.bincount(d, minlength=n)[:n]
    return c


def count_matrix(dtrajs, lag: int, n_states: int | None = None, sliding: bool = True) -> np.ndarray:
    """Transition counts C[i, j] = #(x_t = i, x_{t+lag} = j).

    Pairs are taken from every trajectory separately (no transitions across trajectory
    boundaries).  ``sliding=True`` uses every t (overlapping windows; the maximum-likelihood
    estimate is unbiased but counts are correlated, so use a trajectory bootstrap for errors);
    ``sliding=False`` uses t = 0, lag, 2 lag, ... (independent windows).
    Frames with a negative label are skipped.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1 frame")
    ds = _as_list(dtrajs)
    n = n_states if n_states is not None else n_states_of(ds)
    c = np.zeros(n * n, dtype=np.float64)
    for d in ds:
        if len(d) <= lag:
            continue
        a = d[:-lag] if sliding else d[:-lag][::lag]
        b = d[lag:] if sliding else d[lag:][::lag]
        ok = (a >= 0) & (b >= 0)
        c += np.bincount(a[ok] * n + b[ok], minlength=n * n)[: n * n]
    return c.reshape(n, n)


def strongly_connected_sets(c: np.ndarray):
    """Strongly connected components of the graph c > 0, sorted by total count (largest first)."""
    n_comp, lab = connected_components(csr_matrix(c > 0), directed=True, connection="strong")
    sets = [np.where(lab == i)[0] for i in range(n_comp)]
    weight = [c[np.ix_(s, s)].sum() for s in sets]
    order = np.argsort(weight)[::-1]
    return [sets[i] for i in order]


def largest_connected_set(c: np.ndarray) -> np.ndarray:
    return strongly_connected_sets(c)[0]
