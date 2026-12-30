"""Validation of Markov state models: implied timescales vs lag, Chapman-Kolmogorov test,
detection of stuck / unconnected trajectory sets.

All uncertainty estimates resample whole trajectories (the independent units when the data
are many short runs) with replacement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .counts import _as_list, count_matrix, largest_connected_set, n_states_of, state_counts, \
    strongly_connected_sets
from .discretize import kmeans
from .estimate import MSM, estimate_reversible, eigen, timescales_from_eigenvalues


def bootstrap_trajectories(dtrajs, n_boot: int, seed: int = 0):
    """Yield n_boot lists of trajectories drawn with replacement (same number as the input)."""
    ds = _as_list(dtrajs)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield [ds[i] for i in rng.integers(0, len(ds), len(ds))]


# --------------------------------------------------------------------------- implied timescales
def implied_timescales(dtrajs, lags, k: int = 3, n_boot: int = 50, dt: float = 1.0, seed: int = 0,
                       reversible: bool = True, sliding: bool = True) -> dict:
    """Implied timescales t_i(lag) = -lag dt / ln lambda_i(lag), i = 1..k, with bootstrap errors.

    Returns a dict with ``lags`` (frames), ``its`` (n_lags, k) from all data, ``se`` (bootstrap
    standard deviation), ``lo``/``hi`` (2.5 / 97.5 percentiles), ``active_fraction`` per lag and
    ``eigenvalues``.  Each bootstrap sample is estimated on its own largest connected set;
    replicates with fewer than k + 1 connected states are dropped (``n_valid`` counts the rest).
    """
    ds = _as_list(dtrajs)
    n = n_states_of(ds)
    lags = [int(l) for l in lags]

    def one(trajs, lag):
        m = MSM.estimate(trajs, lag, dt, reversible, sliding, n_states=n)
        if len(m.active_set) < k + 1:
            return None
        return m

    its = np.full((len(lags), k), np.nan)
    ev = np.full((len(lags), k + 1), np.nan)
    act = np.zeros(len(lags))
    for a, lag in enumerate(lags):
        m = one(ds, lag)
        if m is not None:
            its[a] = m.timescales(k)
            ev[a] = m.eigenvalues(k + 1)
            act[a] = m.active_fraction()
    boot = np.full((n_boot, len(lags), k), np.nan)
    for b, sample in enumerate(bootstrap_trajectories(ds, n_boot, seed)):
        for a, lag in enumerate(lags):
            m = one(sample, lag)
            if m is not None:
                boot[b, a] = m.timescales(k)
    with np.errstate(all="ignore"):
        fin = np.where(np.isfinite(boot), boot, np.nan)
        se = np.nanstd(fin, axis=0)
        lo = np.nanpercentile(fin, 2.5, axis=0)
        hi = np.nanpercentile(fin, 97.5, axis=0)
    n_valid = np.sum(np.isfinite(boot[:, :, 0]), axis=0)
    return dict(lags=np.array(lags), dt=dt, its=its, se=se, lo=lo, hi=hi, boot=boot,
                eigenvalues=ev, active_fraction=act, n_valid=n_valid)


def its_flatness(res: dict, i: int = 0, lag_min: int | None = None, rtol: float = 0.15,
                 z: float = 2.0) -> dict:
    """Is implied timescale i flat in the lag?  (Markovianity indicator, necessary not sufficient.)

    Over all lags >= lag_min the timescale must stay within max(rtol * median, z * bootstrap se)
    of the median.  Returns ``flat`` (bool) and the largest relative deviation.
    """
    lags = res["lags"]
    sel = np.ones(len(lags), bool) if lag_min is None else lags >= lag_min
    t = res["its"][sel, i]
    s = res["se"][sel, i]
    if len(t) < 2 or not np.all(np.isfinite(t)):
        return dict(flat=False, max_rel_dev=np.nan, median=np.nan, reason="not enough finite values")
    med = float(np.median(t))
    dev = np.abs(t - med)
    ok = dev <= np.maximum(rtol * med, z * np.nan_to_num(s))
    return dict(flat=bool(ok.all()), max_rel_dev=float(dev.max() / med), median=med, lags=lags[sel])


# --------------------------------------------------------------------------- metastable sets
def metastable_sets(msm: MSM, n_sets: int = 2, seed: int = 0):
    """Coarse sets from the dominant right eigenvectors (sign split for 2 sets, k-means for more).

    Returns a list of arrays of ORIGINAL state indices (states outside the active set are not
    assigned).  Sets are ordered by decreasing stationary weight.
    """
    w, r = eigen(msm.transition_matrix, msm.pi, msm.reversible, n_sets)
    if n_sets == 2:
        lab = (r[:, 1] > 0).astype(int)
        # pi-weighted mean of psi_2 is zero, so the sign split is the natural cut
    else:
        feat = r[:, 1:n_sets]
        _, lab, _ = kmeans(feat, n_sets, np.random.default_rng(seed))
    sets = [msm.active_set[lab == i] for i in range(n_sets) if np.any(lab == i)]
    sets.sort(key=lambda s: -msm.pi_full()[s].sum())
    return sets


# --------------------------------------------------------------------------- Chapman-Kolmogorov
def _common_models(counts, lags, dt, start=None):
    """MSMs at all lags on the common strongly connected set of the restricted count matrices
    (iterated, optionally starting inside the set ``start``)."""
    act = np.arange(len(counts[0])) if start is None else np.asarray(start)
    while True:
        sets = []
        for c in counts:
            sub = c[np.ix_(act, act)]
            sets.append(act[np.sort(largest_connected_set(sub))])
        new = sets[0]
        for s in sets[1:]:
            new = np.intersect1d(new, s)
        if len(new) == len(act):
            break
        act = new
        if len(act) < 2:
            raise ValueError("no common connected set across the CK lags")
    models = [MSM.from_counts(c, l, dt, True, active_set=act) for c, l in zip(counts, lags)]
    return act, models


def _ck_curves(counts, lags, dt, sets_local, start=None):
    """Predicted and estimated P(A -> A) at k = 1..K for each set, common p0 = pi_tau restricted."""
    act, models = _common_models(counts, lags, dt, start)
    m1 = models[0]
    out_pred, out_est = [], []
    for s in sets_local:
        idx = np.where(np.isin(act, s))[0]
        if len(idx) == 0:
            raise ValueError("a set has no state in the common active set")
        p0 = np.zeros(len(act))
        p0[idx] = m1.pi[idx]
        p0 /= p0.sum()
        ind = np.zeros(len(act))
        ind[idx] = 1.0
        pred, est = [], []
        v = p0.copy()
        for k, mk in enumerate(models, start=1):
            v = v @ m1.transition_matrix
            pred.append(float(v @ ind))
            est.append(float(p0 @ mk.transition_matrix @ ind))
        out_pred.append(pred)
        out_est.append(est)
    return act, np.array(out_pred), np.array(out_est)


def chapman_kolmogorov(dtrajs, lag: int, sets, k_max: int = 4, n_boot: int = 100, dt: float = 1.0,
                       seed: int = 0, z: float = 3.0, atol: float = 0.01, sliding: bool = True) -> dict:
    """Chapman-Kolmogorov test T(k tau) = T(tau)^k on coarse sets (Prinz et al. 2011).

    For every set A the probability of being in A at time k tau, starting from the stationary
    distribution restricted to A, is predicted by the model at lag tau (``pred``) and estimated by
    a separate model at lag k tau (``est``).  The difference d_k = pred - est is bootstrapped over
    trajectories.  A set/k passes when |d_k| <= z * sd(d_k) + atol (pre-registered defaults: z = 3,
    atol = 0.01); the test passes when every set and every k passes.

    ``sets`` are lists of ORIGINAL state indices.  Returns a dict with ``passed``, per-(set, k)
    arrays ``pred``, ``est``, ``diff``, ``sd``, ``ok`` and bootstrap percentiles.
    """
    ds = _as_list(dtrajs)
    n = n_states_of(ds)
    lags = [lag * k for k in range(1, k_max + 1)]
    counts = [count_matrix(ds, l, n, sliding) for l in lags]
    act, pred, est = _ck_curves(counts, lags, dt, [np.asarray(s) for s in sets])
    sets_local = [np.asarray(s) for s in sets]
    diffs = []
    pb, eb = [], []
    for sample in bootstrap_trajectories(ds, n_boot, seed):
        cb = [count_matrix(sample, l, n, sliding) for l in lags]
        # the replicate's own common connected set inside the full-sample one: rarely visited states can lose
        # all incoming counts in a resample and a reversible MLE on such data does not converge
        try:
            act_b, pr, es = _ck_curves(cb, lags, dt, [np.asarray(s_) for s_ in sets], start=act)
        except ValueError:
            continue
        pb.append(pr)
        eb.append(es)
    pb, eb = np.array(pb), np.array(eb)
    diff = pred - est
    sd = (pb - eb).std(axis=0) if len(pb) > 1 else np.full_like(diff, np.nan)
    ok = np.abs(diff) <= z * np.nan_to_num(sd, nan=np.inf) + atol
    return dict(passed=bool(ok.all()), ks=np.arange(1, k_max + 1), lag=lag, dt=dt, pred=pred, est=est,
                diff=diff, sd=sd, ok=ok, z=z, atol=atol, n_boot_valid=len(pb), active_set=act,
                pred_ci=np.percentile(pb, [2.5, 97.5], axis=0) if len(pb) > 1 else None,
                est_ci=np.percentile(eb, [2.5, 97.5], axis=0) if len(eb) > 1 else None)


# --------------------------------------------------------------------------- stuck data
@dataclass
class StuckReport:
    flags: list = field(default_factory=list)  # (code, severity, message)
    stats: dict = field(default_factory=dict)

    def add(self, code, severity, message):
        self.flags.append((code, severity, message))

    @property
    def errors(self):
        return [f for f in self.flags if f[1] == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self):
        return [f[0] for f in self.flags]

    def __str__(self):
        head = "OK" if self.ok else "STUCK/UNRELIABLE"
        return head + "\n" + "\n".join(f"  [{s}] {c}: {m}" for c, s, m in self.flags)


def stuck_report(dtrajs, lag: int, sets=None, dt: float = 1.0, min_crossings: int = 10,
                 min_component_fraction: float = 0.05, max_frozen_fraction: float = 0.5,
                 min_state_counts: int = 10) -> StuckReport:
    """Flag trajectory sets that cannot support an equilibrium / kinetic MSM.

    Errors (the data are stuck): the count graph has several strongly connected components each
    holding >= ``min_component_fraction`` of the frames (``disconnected``); a set is never visited
    (``set_unvisited``); fewer than ``min_crossings`` observed transitions between the sets in
    either direction at lag ``lag`` (``few_crossings``); more than ``max_frozen_fraction`` of the
    trajectories stay in one discrete state (``frozen_trajectories``).
    Warnings: the slowest implied timescale exceeds the longest trajectory (``its_unresolved``;
    expected for rare events, then only the stationary distribution of well-connected parts and
    rates via many crossings are meaningful), many sparsely populated states (``sparse_states``),
    a small active set (``small_active_set``).
    ``sets`` are lists of state indices; if None they are taken from the slowest eigenvector of
    the active set when it is connected, and the crossing test is then skipped otherwise.
    """
    ds = _as_list(dtrajs)
    n = n_states_of(ds)
    rep = StuckReport()
    lens = np.array([len(d) for d in ds])
    n_frames = int(lens.sum())
    frozen = np.array([len(np.unique(d[d >= 0])) <= 1 for d in ds])
    rep.stats.update(n_traj=len(ds), n_frames=n_frames, frozen_fraction=float(frozen.mean()),
                     longest=int(lens.max()))
    if frozen.mean() > max_frozen_fraction:
        rep.add("frozen_trajectories", "error",
                f"{frozen.mean():.2f} of the trajectories visit a single discrete state")

    c = count_matrix(ds, lag, n)
    sc = state_counts(ds, n)
    comps = strongly_connected_sets(c)
    frac = [float(sc[s].sum() / max(sc.sum(), 1)) for s in comps]
    big = [f for f in frac if f >= min_component_fraction]
    rep.stats["component_frame_fractions"] = frac[:6]
    if len(big) > 1:
        rep.add("disconnected", "error",
                f"{len(big)} strongly connected components hold >= {min_component_fraction:.0%} of the "
                f"frames each: {[round(f, 3) for f in big]} (no transitions between them at lag {lag})")
    act = np.sort(comps[0])
    rep.stats["active_states"] = len(act)
    if len(act) < max(2, 0.5 * np.count_nonzero(sc)):
        rep.add("small_active_set", "warn", f"active set has {len(act)} of {np.count_nonzero(sc)} populated states")
    sparse = int(np.sum((sc > 0) & (sc < min_state_counts)))
    if sparse > 0.2 * max(np.count_nonzero(sc), 1):
        rep.add("sparse_states", "warn", f"{sparse} populated states have < {min_state_counts} frames")

    msm = None
    if len(act) >= 3:
        msm = MSM.from_counts(c, lag, dt, True, active_set=act)
        t1 = msm.timescales(1)[0]
        rep.stats["its_1"] = float(t1)
        if np.isfinite(t1) and t1 > lens.max() * dt:
            rep.add("its_unresolved", "warn",
                    f"slowest implied timescale {t1:.3g} exceeds the longest trajectory {lens.max() * dt:.3g}")
    if sets is None and msm is not None and len(big) == 1:
        sets = metastable_sets(msm, 2)
    if sets is not None:
        sets = [np.asarray(s) for s in sets]
        lab = np.full(n, -1)
        for i, s in enumerate(sets):
            lab[s] = i
        visits = [int(sc[s].sum()) for s in sets]
        rep.stats["set_frames"] = visits
        for i, v in enumerate(visits):
            if v == 0:
                rep.add("set_unvisited", "error", f"set {i} holds no frame")
        k = len(sets)
        cross = np.zeros((k, k), dtype=int)
        for d in ds:
            # non-overlapping windows; windows outside every set are skipped, so a transition
            # through intermediate states counts as a change of the last visited set
            w = d[::lag]
            x = np.where(w >= 0, lab[w], -1)
            x = x[x >= 0]
            if len(x) > 1:
                np.add.at(cross, (x[:-1], x[1:]), 1)
        off = cross - np.diag(np.diag(cross))
        rep.stats["set_transitions"] = cross.tolist()
        if k >= 2 and (off.sum(axis=1)[:k].min() < min_crossings or off.sum(axis=0).min() < min_crossings):
            rep.add("few_crossings", "error",
                    f"transitions between sets (rows from, cols to, non-overlapping windows at lag {lag}): "
                    f"{off.tolist()}; need >= {min_crossings} out of and into every set")
        mixed = np.array([len(set(lab[d[d >= 0]]) - {-1}) > 1 for d in ds])
        rep.stats["trajectory_mixing_fraction"] = float(mixed.mean())
    return rep
