"""k-means discretisation (numpy only).

The discretiser is fitted on a stacked feature array and assigns every frame of every
trajectory to its nearest centre.  Features are standardised (per-column scale given by the
fit data, or user supplied) so that e.g. a hydrogen-bond count and a distance are comparable.
"""
from __future__ import annotations

import numpy as np


def _sqdist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared distances between rows of x (n, d) and rows of c (k, d)."""
    return (np.sum(x * x, axis=1)[:, None] - 2.0 * x @ c.T + np.sum(c * c, axis=1)[None, :]).clip(min=0.0)


def _assign(x: np.ndarray, c: np.ndarray, chunk: int = 200000) -> np.ndarray:
    out = np.empty(len(x), dtype=np.int64)
    for s in range(0, len(x), chunk):
        out[s:s + chunk] = np.argmin(_sqdist(x[s:s + chunk], c), axis=1)
    return out


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, max_iter: int = 100, tol: float = 1e-6,
           n_init: int = 3):
    """k-means with k-means++ seeding.  Returns (centres (k, d), labels (n,), inertia).

    Empty clusters are re-seeded with the point farthest from its centre.  The best of
    ``n_init`` restarts (lowest inertia) is returned.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if k < 1:
        raise ValueError("k must be >= 1")
    if n < k:
        raise ValueError(f"need at least k={k} points, got {n}")
    best = None
    for _ in range(n_init):
        # k-means++ seeding
        c = np.empty((k, x.shape[1]))
        c[0] = x[rng.integers(n)]
        d2 = _sqdist(x, c[:1])[:, 0]
        for i in range(1, k):
            tot = d2.sum()
            if tot <= 0.0:  # all remaining points coincide with a centre
                c[i] = x[rng.integers(n)]
            else:
                c[i] = x[rng.choice(n, p=d2 / tot)]
            d2 = np.minimum(d2, _sqdist(x, c[i:i + 1])[:, 0])
        prev = np.inf
        for _ in range(max_iter):
            d2 = _sqdist(x, c)
            lab = np.argmin(d2, axis=1)
            dist = d2[np.arange(n), lab]
            inertia = float(dist.sum())
            cnt = np.bincount(lab, minlength=k)
            for j in range(x.shape[1]):
                c_new = np.bincount(lab, weights=x[:, j], minlength=k)
                nz = cnt > 0
                c[nz, j] = c_new[nz] / cnt[nz]
            for i in np.where(cnt == 0)[0]:  # re-seed empty clusters at the worst-fit point
                j = int(np.argmax(dist))
                c[i] = x[j]
                dist[j] = 0.0
            if prev - inertia <= tol * max(inertia, 1.0):
                break
            prev = inertia
        d2 = _sqdist(x, c)
        lab = np.argmin(d2, axis=1)
        inertia = float(d2[np.arange(n), lab].sum())
        if best is None or inertia < best[2]:
            best = (c.copy(), lab, inertia)
    return best


class KMeansDiscretizer:
    """k-means on (optionally standardised) features.

    Parameters
    ----------
    n_clusters : number of discrete states
    scale : None -> standardise with the std of the fit data; "none" -> raw features;
            array (d,) -> divide the columns by these numbers.
    max_points : subsample (uniformly, seeded) at most this many frames for the fit
    """

    def __init__(self, n_clusters: int, scale=None, seed: int = 0, max_points: int = 50000,
                 n_init: int = 3):
        self.n_clusters = int(n_clusters)
        self.scale = scale
        self.seed = seed
        self.max_points = max_points
        self.n_init = n_init
        self.centers_ = None
        self.scale_ = None

    @property
    def n_states(self) -> int:
        """Number of fitted states (may be below ``n_clusters`` if there are fewer distinct points)."""
        return 0 if self.centers_ is None else len(self.centers_)

    def _prep(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        return x / self.scale_

    def fit(self, trajs):
        """trajs: list of (n_i, d) arrays or one (n, d) array."""
        x = self._stack(trajs)
        if isinstance(self.scale, str) and self.scale == "none":
            self.scale_ = np.ones(x.shape[1])
        elif self.scale is None:
            s = x.std(axis=0)
            self.scale_ = np.where(s > 0, s, 1.0)
        else:
            self.scale_ = np.asarray(self.scale, dtype=float)
        rng = np.random.default_rng(self.seed)
        if len(x) > self.max_points:
            x = x[rng.choice(len(x), self.max_points, replace=False)]
        # unique points can be fewer than k (e.g. integer features): clip k
        k = min(self.n_clusters, len(np.unique(x, axis=0)))
        self.centers_, _, self.inertia_ = kmeans(self._prep(x), k, rng, n_init=self.n_init)
        return self

    @staticmethod
    def _stack(trajs):
        if isinstance(trajs, np.ndarray):
            t = trajs if trajs.ndim == 2 else trajs[:, None]
            return t.astype(float)
        return np.concatenate([np.asarray(t, dtype=float).reshape(len(t), -1) for t in trajs])

    def assign(self, trajs):
        """Return a list of int arrays (one per trajectory), or one array for an array input."""
        if self.centers_ is None:
            raise RuntimeError("fit first")
        if isinstance(trajs, np.ndarray):
            return _assign(self._prep(trajs), self.centers_)
        return [_assign(self._prep(np.asarray(t, dtype=float).reshape(len(t), -1)), self.centers_)
                for t in trajs]

    def fit_assign(self, trajs):
        return self.fit(trajs).assign(trajs)
