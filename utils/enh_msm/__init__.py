"""enh_msm: Markov state models and adaptive sampling for many short oxDNA runs.

Stand-alone (numpy + scipy only). Import with the ``utils`` directory on ``sys.path``::

    import sys; sys.path.insert(0, "<oxDNA>/utils")
    import enh_msm

Modules
-------
discretize   k-means discretisation of feature trajectories (no heavy dependencies)
counts       sliding-window count matrices, strongly connected sets
estimate     reversible maximum-likelihood transition matrix, ``MSM`` object
validation   implied timescales vs lag (bootstrap), Chapman-Kolmogorov test, stuck-data flags
tpt          committor, mean first passage times and rates (transition path theory)
adaptive     least-counts / inverse-count adaptive driver with pluggable runners
oxdna_io     minimal oxDNA topology / configuration / trajectory parser and writer, features
"""

from . import adaptive, counts, discretize, estimate, oxdna_io, tpt, validation  # noqa: F401
from .discretize import KMeansDiscretizer, kmeans
from .counts import count_matrix, strongly_connected_sets, largest_connected_set, state_counts
from .estimate import MSM, estimate_reversible, estimate_nonreversible, stationary_distribution
from .validation import (implied_timescales, its_flatness, chapman_kolmogorov, metastable_sets,
                         stuck_report, bootstrap_trajectories)
from .tpt import committors, mfpt_to_set, tpt_rates
from .adaptive import (AdaptiveDriver, FunctionRunner, OxDNARunner, OxpyRunner, select_starts,
                       RunResult)

__all__ = [n for n in dir() if not n.startswith("_")]
