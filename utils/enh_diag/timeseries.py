"""Time-series diagnostics: autocorrelation, ESS, block averaging, equilibration detection, R-hat, two-sided tests.

numpy/scipy only.  Conventions and every threshold are documented (as HYPOTHESIS) in PROTOCOL_diag.md, items C1-C8.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

SOKAL_C = 5.0               # C1 window constant
RELIABLE_FACTOR = 50.0      # C1 estimate flagged unreliable below N = 50 tau
KS_CRIT_95 = 1.358          # asymptotic two-sample KS 5 % point (used for the noise floor only)


# ---------------------------------------------------------------- autocorrelation, tau_int, ESS
def autocorrelation(x):
    """Normalised autocorrelation function rho(0..n-1) (biased estimator, FFT).  Constant series give rho = [1, 0, ...]."""
    x = np.asarray(x, dtype=float)
    n = x.size
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        out = np.zeros(n)
        out[0] = 1.0
        return out
    return ac / ac[0]


@dataclass
class TauResult:
    tau: float                  # integrated autocorrelation time in samples (>= 1)
    window: int                 # summation window M
    window_found: bool          # Sokal rule satisfied before the end of the series
    reliable: bool              # window_found and N >= 50 tau
    constant: bool              # zero variance
    n: int

    @property
    def ess(self):
        return self.n / self.tau

    def as_dict(self):
        return dict(tau=self.tau, window=self.window, window_found=self.window_found, reliable=self.reliable,
                    constant=self.constant, n=self.n, ess=self.ess)


def tau_int(x, c=SOKAL_C):
    """Integrated autocorrelation time with Sokal's automatic window (PROTOCOL C1, C2)."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 3:
        return TauResult(float(max(n, 1)), 0, False, False, True, n)
    if np.ptp(x) == 0.0 or not np.isfinite(x).all():
        return TauResult(float(n), n - 1, False, False, True, n)
    rho = autocorrelation(x)
    taus = 2.0 * np.cumsum(rho) - 1.0          # taus[m] = 1 + 2 sum_{t=1..m} rho(t)
    m = np.arange(n)
    ok = np.nonzero(m >= c * taus)[0]
    if ok.size:
        w = int(ok[0])
        tau = float(taus[w])
        found = True
    else:
        w = n - 1
        tau = float(taus[-1])
        found = False
    tau = max(tau, 1.0)
    return TauResult(tau, w, found, bool(found and n >= RELIABLE_FACTOR * tau), False, n)


def ess(x, c=SOKAL_C):
    return tau_int(x, c).ess


def thin_stride(tau):
    """Stride that yields (approximately) independent samples: ceil(2 tau_int) (PROTOCOL C3)."""
    return max(1, int(math.ceil(2.0 * tau)))


def sem_ess(x, c=SOKAL_C):
    """Standard error of the mean from the ESS: sqrt(var / ESS); 0 for a constant series."""
    x = np.asarray(x, dtype=float)
    t = tau_int(x, c)
    if t.constant:
        return 0.0
    return float(np.sqrt(x.var(ddof=1) / t.ess))


# ---------------------------------------------------------------- block averaging
@dataclass
class BlockResult:
    block_size: np.ndarray
    n_blocks: np.ndarray
    sem: np.ndarray
    naive_sem: float
    plateau: bool
    sem_plateau: float | None
    spread: float | None
    tolerance: float | None
    usable_levels: int
    mean: float = 0.0

    def as_dict(self):
        return dict(plateau=self.plateau, sem_plateau=self.sem_plateau, naive_sem=self.naive_sem, spread=self.spread,
                    tolerance=self.tolerance, usable_levels=self.usable_levels, mean=self.mean,
                    block_size=self.block_size.tolist(), n_blocks=self.n_blocks.tolist(), sem=self.sem.tolist())


def block_average(x, min_blocks=16, rel_tol=0.10, noise_sigmas=2.0):
    """Flyvbjerg-Petersen blocking by halving with a plateau check (PROTOCOL C5).

    Plateau: relative spread (max-min)/mean of the SEM over the last three levels that still have >= min_blocks blocks
    is <= rel_tol + noise_sigmas / sqrt(2 (n_blocks_last - 1)), and the plateau SEM is not below (1 - tolerance) times the naive SEM.
    """
    x = np.asarray(x, dtype=float).ravel()
    sizes, nbl, sems = [], [], []
    cur = x.copy()
    size = 1
    while cur.size >= 4:
        nb = cur.size
        sems.append(float(np.sqrt(cur.var(ddof=1) / (nb - 1))) if nb > 1 else float("nan"))
        sizes.append(size)
        nbl.append(nb)
        if nb % 2:
            cur = cur[:-1]
        cur = 0.5 * (cur[0::2] + cur[1::2])
        size *= 2
    sizes, nbl, sems = np.array(sizes), np.array(nbl), np.array(sems)
    usable = np.nonzero(nbl >= min_blocks)[0]
    naive = float(sems[0]) if sems.size else float("nan")
    res = BlockResult(sizes, nbl, sems, naive, False, None, None, None, int(usable.size), float(x.mean()) if x.size else 0.0)
    if usable.size < 3 or naive == 0.0 or not np.isfinite(naive):
        if naive == 0.0:        # constant series: nothing to average
            res.plateau, res.sem_plateau, res.spread = False, 0.0, 0.0
        return res
    last = usable[-3:]
    s = sems[last]
    mean_s = float(s.mean())
    spread = float((s.max() - s.min()) / mean_s)
    tol = rel_tol + noise_sigmas / math.sqrt(2.0 * (nbl[last[-1]] - 1))
    res.spread, res.tolerance, res.sem_plateau = spread, tol, mean_s
    res.plateau = bool(spread <= tol and mean_s >= (1.0 - tol) * naive)
    return res


# ---------------------------------------------------------------- equilibration detection (Chodera)
@dataclass
class EquilResult:
    t0: int
    g: float
    neff: float
    candidates: np.ndarray
    neff_curve: np.ndarray
    at_limit: bool = False      # t0 sits at the search limit: no stationary part found (equilibration NOT detected)

    def as_dict(self):
        return dict(t0=self.t0, g=self.g, neff=self.neff, at_limit=self.at_limit)


def detect_equilibration(x, n_candidates=100, max_frac=0.5, c=SOKAL_C):
    """Chodera (2016) equilibration detection: t0 maximising Neff = (N - t0)/g(t0) (PROTOCOL C4)."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 10:
        return EquilResult(0, float(n), 1.0, np.array([0]), np.array([1.0]))
    cand = np.unique(np.linspace(0, int(max_frac * n), n_candidates).astype(int))
    curve = np.empty(cand.size)
    gs = np.empty(cand.size)
    for i, t0 in enumerate(cand):
        t = tau_int(x[t0:], c)
        gs[i] = t.tau
        curve[i] = (n - t0) / t.tau
    best = int(np.argmax(curve))      # argmax returns the first (smallest t0) maximum
    limit = bool(cand[best] >= 0.95 * cand[-1] and cand[-1] > 0)
    return EquilResult(int(cand[best]), float(gs[best]), float(curve[best]), cand, curve, limit)


# ---------------------------------------------------------------- R-hat
def _rhat_classic(chains):
    chains = np.asarray(chains, dtype=float)
    m, n = chains.shape
    if m < 2 or n < 2:
        return float("nan")
    w = chains.var(axis=1, ddof=1).mean()
    b = n * chains.mean(axis=1).var(ddof=1)
    if w == 0.0:
        return float("inf") if b > 0 else 1.0
    var_plus = (n - 1) / n * w + b / n
    return float(math.sqrt(var_plus / w))


def _rank_normalise(chains):
    from scipy.stats import rankdata
    flat = np.asarray(chains, dtype=float).ravel()
    r = rankdata(flat, method="average")
    z = ndtri((r - 0.375) / (flat.size + 0.25))
    return z.reshape(np.shape(chains))


def split_rhat(chains):
    """Split R-hat over chains (list of 1-D arrays, truncated to equal length, each split in halves; PROTOCOL C6).

    Returns dict with classic, bulk (rank-normalised) and folded values and 'rhat' = max(bulk, folded)."""
    n = min(len(c) for c in chains)
    half = n // 2
    if half < 2:
        return dict(rhat=float("nan"), rhat_classic=float("nan"), rhat_bulk=float("nan"), rhat_folded=float("nan"))
    parts = []
    for c in chains:
        c = np.asarray(c, dtype=float)[len(c) - n:]
        parts.append(c[:half])
        parts.append(c[half:2 * half])
    parts = np.array(parts)
    classic = _rhat_classic(parts)
    bulk = _rhat_classic(_rank_normalise(parts))
    med = np.median(parts)
    folded = _rhat_classic(_rank_normalise(np.abs(parts - med)))
    vals = [v for v in (bulk, folded) if not math.isnan(v)]
    return dict(rhat=max(vals) if vals else float("nan"), rhat_classic=classic, rhat_bulk=bulk, rhat_folded=folded)


# ---------------------------------------------------------------- two-sided and drift tests
def ks_distance(a, b):
    a = np.sort(np.asarray(a, dtype=float).ravel())
    b = np.sort(np.asarray(b, dtype=float).ravel())
    allv = np.concatenate([a, b])
    fa = np.searchsorted(a, allv, side="right") / a.size
    fb = np.searchsorted(b, allv, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def jsd(a, b, bins=40):
    """Jensen-Shannon divergence (base 2, in [0, 1]) of two samples on common bins."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if lo == hi:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    pa = np.histogram(a, edges)[0].astype(float)
    pb = np.histogram(b, edges)[0].astype(float)
    pa /= pa.sum()
    pb /= pb.sum()
    m = 0.5 * (pa + pb)

    def kl(p, q):
        k = p > 0
        return float(np.sum(p[k] * np.log2(p[k] / q[k])))
    return 0.5 * kl(pa, m) + 0.5 * kl(pb, m)


def _group_mean_sem(chains, c=SOKAL_C):
    """Pooled mean (weighted by length) and SEM from per-chain ESS of a group of chains, and group ESS."""
    n_i, m_i, v_i, e_i = [], [], [], []
    for ch in chains:
        ch = np.asarray(ch, dtype=float)
        t = tau_int(ch, c)
        n_i.append(ch.size)
        m_i.append(ch.mean())
        v_i.append(0.0 if t.constant else ch.var(ddof=1) / t.ess)
        e_i.append(t.ess)
    n_i, m_i, v_i = np.array(n_i, float), np.array(m_i), np.array(v_i)
    mean = float((n_i * m_i).sum() / n_i.sum())
    var = float(((n_i ** 2) * v_i).sum() / n_i.sum() ** 2)
    return mean, math.sqrt(var), float(np.sum(e_i))


def two_sided_test(side_a, side_b, z_max=2.0, ks_max=0.2, rhat_max=1.05):
    """Agreement of two groups of chains started from the two sides (PROTOCOL C7).

    `side_a`, `side_b`: lists of 1-D arrays (burn-in already removed).  Returns the numbers and the flags."""
    mean_a, sem_a, ess_a = _group_mean_sem(side_a)
    mean_b, sem_b, ess_b = _group_mean_sem(side_b)
    den = math.hypot(sem_a, sem_b)
    if den == 0.0:
        z = 0.0 if mean_a == mean_b else float("inf")
    else:
        z = abs(mean_a - mean_b) / den
    pa = np.concatenate([np.asarray(c, float) for c in side_a])
    pb = np.concatenate([np.asarray(c, float) for c in side_b])
    d = ks_distance(pa, pb)
    n1, n2 = max(ess_a, 1.0), max(ess_b, 1.0)
    noise = KS_CRIT_95 * math.sqrt((n1 + n2) / (n1 * n2))
    rh = split_rhat([np.asarray(c, float) for c in list(side_a) + list(side_b)])
    return dict(mean_a=mean_a, mean_b=mean_b, sem_a=sem_a, sem_b=sem_b, z=z, ks=d, ks_noise95=noise,
                jsd=jsd(pa, pb), rhat=rh["rhat"], rhat_classic=rh["rhat_classic"], ess_a=ess_a, ess_b=ess_b,
                z_ok=bool(z <= z_max), ks_ok=bool(d <= ks_max), rhat_ok=bool(rh["rhat"] <= rhat_max),
                agree=bool(z <= z_max and d <= ks_max))


def drift_test(x, c=SOKAL_C, z_max=1.0):
    """Drift between the two halves of a (burn-in free) series (PROTOCOL C8)."""
    x = np.asarray(x, dtype=float).ravel()
    h = x.size // 2
    a, b = x[:h], x[h:2 * h]
    ma, mb = a.mean(), b.mean()
    sa, sb = sem_ess(a, c), sem_ess(b, c)
    den = math.hypot(sa, sb)
    if den == 0.0:
        z = 0.0 if ma == mb else float("inf")
    else:
        z = abs(mb - ma) / den
    return dict(mean_first=float(ma), mean_second=float(mb), sem_first=sa, sem_second=sb, drift_z=z, ok=bool(z <= z_max),
                sd=float(x.std(ddof=1)) if x.size > 1 else 0.0)
