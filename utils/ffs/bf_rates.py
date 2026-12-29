"""Brute-force rates and the equilibrium ratio from long unbiased trajectories, with the labelling used by FFS.

A trajectory is a sequence of observations (every ``dt_obs`` steps) of an integer or float coordinate ``x``. Two disjoint state
sets A and B are given as boolean functions. A frame is labelled by the *last visited* of A and B (frames before the first visit
carry no label and are skipped). Then

    k_AB = (number of label changes A -> B) / (time labelled A)       k_BA likewise,
    K_label = (time labelled B) / (time labelled A) = k_AB / k_BA     (detailed balance of the labelled process),

which is exactly the quantity an FFS run estimates (flux of A-labelled trajectories, B reached before A). Transition times are
resolved only to ``dt_obs`` steps (a short-lived visit between two observations is missed), so ``dt_obs`` must be small against the
residence times. Errors come from the spread over independent trajectories (jackknife over trajectories) and the Poisson error of
the event count.
"""
import math

import numpy as np


def label_counts(x, in_a, in_b, dt_obs):
    """Returns dict with event counts and labelled times (in steps) for one trajectory."""
    ia = np.array([in_a(v) for v in x], bool)
    ib = np.array([in_b(v) for v in x], bool)
    label = 0  # 0 none, 1 A, 2 B
    n_ab = n_ba = 0
    t_a = t_b = 0.0
    for a, b in zip(ia, ib):
        if a:
            if label == 2:
                n_ba += 1
            label = 1
        elif b:
            if label == 1:
                n_ab += 1
            label = 2
        if label == 1:
            t_a += dt_obs
        elif label == 2:
            t_b += dt_obs
    return {"n_ab": n_ab, "n_ba": n_ba, "t_a": t_a, "t_b": t_b}


def summarize(trajs, in_a, in_b, dt_obs):
    per = [label_counts(x, in_a, in_b, dt_obs) for x in trajs]
    n_ab = sum(p["n_ab"] for p in per)
    n_ba = sum(p["n_ba"] for p in per)
    t_a = sum(p["t_a"] for p in per)
    t_b = sum(p["t_b"] for p in per)
    out = {"n_ab": n_ab, "n_ba": n_ba, "t_a": t_a, "t_b": t_b, "n_traj": len(per)}
    if t_a > 0:
        out["k_ab"] = n_ab / t_a
        out["k_ab_se_poisson"] = math.sqrt(max(n_ab, 1)) / t_a
    if t_b > 0:
        out["k_ba"] = n_ba / t_b
        out["k_ba_se_poisson"] = math.sqrt(max(n_ba, 1)) / t_b
    if t_a > 0 and t_b > 0:
        out["K_label"] = t_b / t_a  # population of B-labelled over A-labelled
    if len(per) >= 3:
        def jk(f):
            vals = []
            for i in range(len(per)):
                rest = [p for j, p in enumerate(per) if j != i]
                vals.append(f(sum(p["n_ab"] for p in rest), sum(p["n_ba"] for p in rest),
                              sum(p["t_a"] for p in rest), sum(p["t_b"] for p in rest)))
            vals = np.array(vals)
            return float(math.sqrt((len(per) - 1) / len(per) * np.sum((vals - vals.mean()) ** 2)))
        out["k_ab_se_jack"] = jk(lambda a, b, ta, tb: a / ta if ta else float("nan"))
        out["k_ba_se_jack"] = jk(lambda a, b, ta, tb: b / tb if tb else float("nan"))
        out["K_label_se_jack"] = jk(lambda a, b, ta, tb: tb / ta if ta else float("nan"))
    return out
