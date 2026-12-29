"""Window-exchange (replica-exchange in a bias parameter) diagnostics.

Log model (the format of the R1 umbrella logs and of `toy.window_exchange`):
  x[b, w]       coordinate of the configuration in window w at the END of block b, BEFORE the swap step of block b
  assign[b, w]  replica that sits in window w AFTER the swap step of block b
Replicas start in window = replica index.  Swap trials of block b act on the pairs (k, k+1) with
k = (b + parity_start) % 2, +2, ...  PROTOCOL_diag.md items C12-C14.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ExchangeLog:
    x: np.ndarray
    assign: np.ndarray
    parity_start: int = 0

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.assign = np.asarray(self.assign, dtype=int)
        if self.x.shape != self.assign.shape:
            raise ValueError("x and assign must have the same shape (n_blocks, n_windows)")

    @property
    def n_blocks(self):
        return self.x.shape[0]

    @property
    def n_windows(self):
        return self.x.shape[1]

    def pre_assign(self):
        """assign before the swap step of each block (identity before block 0)."""
        pre = np.empty_like(self.assign)
        pre[0] = np.arange(self.n_windows)
        pre[1:] = self.assign[:-1]
        return pre

    def attempted(self):
        """bool (n_blocks, K-1): was the pair (k, k+1) offered a swap in block b."""
        b = np.arange(self.n_blocks)[:, None]
        k = np.arange(self.n_windows - 1)[None, :]
        return ((b + self.parity_start) % 2) == (k % 2)

    def accepted(self):
        """bool (n_blocks, K-1): pair (k, k+1) was attempted and the two replicas were exchanged."""
        pre, post = self.pre_assign(), self.assign
        sw = (post[:, :-1] == pre[:, 1:]) & (post[:, 1:] == pre[:, :-1]) & (post[:, :-1] != pre[:, :-1])
        return sw & self.attempted()

    def replica_series(self):
        """Coordinate of replica r at block b (pre-swap sample): array (n_blocks, K) indexed [b, r]."""
        pre = self.pre_assign()
        out = np.empty_like(self.x)
        rows = np.arange(self.n_blocks)[:, None]
        out[rows, pre] = self.x
        return out

    def replica_window_path(self):
        """Window label of replica r after block b: array (n_blocks, K) indexed [b, r]."""
        out = np.empty_like(self.assign)
        rows = np.arange(self.n_blocks)[:, None]
        out[rows, self.assign] = np.arange(self.n_windows)[None, :]
        return out


# ---------------------------------------------------------------- acceptance
def swap_acceptance(log: ExchangeLog, burn=0):
    """Per-pair acceptance after `burn` blocks plus median and minimum (PROTOCOL C13)."""
    att = log.attempted()[burn:]
    acc = log.accepted()[burn:]
    n_att = att.sum(axis=0)
    rate = np.where(n_att > 0, acc.sum(axis=0) / np.maximum(n_att, 1), np.nan)
    good = rate[np.isfinite(rate)]
    return dict(per_pair=rate.tolist(), n_attempts=n_att.tolist(), median=float(np.median(good)) if good.size else float("nan"),
                min=float(good.min()) if good.size else float("nan"),
                n_pairs_without_trials=int((n_att == 0).sum()))


# ---------------------------------------------------------------- round trips
def count_round_trips(series, lo, hi, burn=0):
    """Complete excursions lo -> hi -> lo of one trajectory; only excursions that START at or after `burn` count.

    A trip starts at the first sample <= lo (after burn-in), reaches >= hi, and ends at the next sample <= lo."""
    state = 0          # 0: waiting for lo, 1: at lo (armed), 2: seen hi after lo
    trips = 0
    for v in np.asarray(series, float)[burn:]:
        if v <= lo:
            if state == 2:
                trips += 1
            state = 1
        elif v >= hi and state == 1:
            state = 2
    return trips


def count_traversals(series, lo, hi, burn=0):
    """One-way end-to-end traversals: changes between 'last visited the lo end' and 'last visited the hi end' (both
    directions count; a complete round trip is two traversals).  Only samples at or after `burn` are used."""
    last = 0
    n = 0
    for v in np.asarray(series, float)[burn:]:
        if v <= lo:
            if last == 2:
                n += 1
            last = 1
        elif v >= hi:
            if last == 1:
                n += 1
            last = 2
    return n


def round_trips_coordinate(log: ExchangeLog, lo, hi, burn=0):
    """Round trips of every replica in COORDINATE space (PROTOCOL C12)."""
    qr = log.replica_series()
    t = [count_round_trips(qr[:, r], lo, hi, burn) for r in range(log.n_windows)]
    both = [bool(qr[burn:, r].min() <= lo and qr[burn:, r].max() >= hi) for r in range(log.n_windows)]
    return dict(per_replica=t, median=float(np.median(t)), min=int(min(t)), max=int(max(t)),
                replicas_visiting_both=int(sum(both)), max_coordinate=float(qr[burn:].max()), min_coordinate=float(qr[burn:].min()))


def round_trips_label(log: ExchangeLog, burn=0):
    """Round trips in window-label space (window 0 -> top -> 0), for comparison with R1; never gated."""
    path = log.replica_window_path()
    top = log.n_windows - 1
    t = [count_round_trips(path[:, r], 0, top, burn) for r in range(log.n_windows)]
    tr = [count_traversals(path[:, r], 0, top, burn) for r in range(log.n_windows)]
    return dict(per_replica=t, median=float(np.median(t)), total=int(sum(t)), traversals_total=int(sum(tr)),
                traversals_per_replica=tr)


# ---------------------------------------------------------------- swap-rule check
def swap_rule_check(log: ExchangeLog, u, burn=0, z_max=4.0, rel_max=0.05):
    """Recompute min(1, exp(lr)) for every executed swap trial from the logged pre-swap coordinates and compare with
    the executed outcome (PROTOCOL C14).

    `u(k, x)` = reduced bias energy of window k at coordinates x (vectorised in x).
    lr = -(u_k(x_{k+1}) + u_{k+1}(x_k)) + (u_k(x_k) + u_{k+1}(x_{k+1})); the exchange of the two configurations is
    accepted with min(1, exp(lr)).  A wrong rule shows up as a significant gap between observed and predicted rates."""
    att = log.attempted()
    acc = log.accepted()
    K = log.n_windows
    pooled_obs = pooled_pred = pooled_var = 0.0
    n_tot = 0
    per_pair = []
    all_p, all_o = [], []
    for k in range(K - 1):
        blocks = np.nonzero(att[:, k])[0]
        blocks = blocks[blocks >= burn]
        if blocks.size == 0:
            per_pair.append(None)
            continue
        xa, xb = log.x[blocks, k], log.x[blocks, k + 1]
        lr = -(u(k, xb) + u(k + 1, xa)) + (u(k, xa) + u(k + 1, xb))
        p = np.minimum(1.0, np.exp(np.minimum(lr, 0.0)))
        obs = acc[blocks, k].astype(float)
        var = float((p * (1 - p)).sum())
        diff = float(obs.sum() - p.sum())
        z = diff / math.sqrt(var) if var > 0 else (0.0 if abs(diff) < 1e-9 else math.copysign(float("inf"), diff))
        per_pair.append(dict(n=int(blocks.size), observed=float(obs.mean()), predicted=float(p.mean()), z=z))
        all_p.append(p)
        all_o.append(obs)
        pooled_obs += obs.sum()
        pooled_pred += p.sum()
        pooled_var += var
        n_tot += blocks.size
    diff = pooled_obs - pooled_pred
    z = diff / math.sqrt(pooled_var) if pooled_var > 0 else (0.0 if abs(diff) < 1e-9 else math.copysign(float("inf"), diff))
    obs_rate = pooled_obs / max(n_tot, 1)
    pred_rate = pooled_pred / max(n_tot, 1)
    rel = abs(obs_rate - pred_rate) / max(pred_rate, 1e-12)
    worst_pair_z = max((abs(d["z"]) for d in per_pair if d is not None), default=0.0)
    # reliability by predicted probability: a rule can match in aggregate and still be wrong conditionally
    bins_out = []
    worst_bin_z = 0.0
    if all_p:
        P, O = np.concatenate(all_p), np.concatenate(all_o)
        for lo_, hi_ in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.0 + 1e-12)):
            m = (P >= lo_) & (P < hi_)
            if m.sum() >= 100:
                v = float((P[m] * (1 - P[m])).sum())
                zb = (O[m].sum() - P[m].sum()) / math.sqrt(v) if v > 0 else 0.0
                worst_bin_z = max(worst_bin_z, abs(zb))
                bins_out.append(dict(p_lo=lo_, n=int(m.sum()), observed=float(O[m].mean()), predicted=float(P[m].mean()), z=float(zb)))
    wrong = bool(abs(z) > z_max or (worst_pair_z > z_max and rel > rel_max) or worst_bin_z > 2 * z_max)
    return dict(observed=obs_rate, predicted=pred_rate, z=z, relative_gap=rel, worst_pair_abs_z=worst_pair_z,
                worst_bin_abs_z=worst_bin_z, reliability=bins_out, per_pair=per_pair, n_trials=int(n_tot), rule_ok=not wrong)
