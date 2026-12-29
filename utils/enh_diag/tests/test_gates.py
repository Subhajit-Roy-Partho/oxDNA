import copy

import pytest

from enh_diag import gates


def ideal():
    return dict(
        e1=dict(n_starts=dict(folded=2, unfolded=2), seeds_recorded=True, windows=[dict(z=0.5, ks=0.08)] * 10),
        e2=dict(burn_in_method="chodera", windows=[dict(drift_z=0.4, equilibrated=True)] * 10),
        e3=dict(windows=[dict(ess=300.0, n_over_tau=300.0)] * 10, bins=[dict(bin=i, thinned_count=120) for i in range(12)]),
        e4=dict(plateau=[True] * 10, dg_ci=[dict(q_fold=0, width=0.8)]),
        e5=dict(half_dF_max=0.6, seed_dF_max=0.8, wham_mbar_dG_diff=0.01, overlap_min=0.12),
        e6=dict(scan=dict(range=0.4, all_defined=True), q_fold_from_structure=True),
        e7=dict(committor=dict(adequate=True, shots_ok=True)),
        e8=dict(method="exchange", swap=dict(median=0.35, min=0.2), round_trips=dict(min=4, median=7), rule_ok=True),
        e9=dict(known_answer_reproduced=True, wrong_rule_detected=True),
    )


def test_ideal_result_passes_every_gate():
    v = gates.evaluate_gates(ideal())
    assert v["summary"]["all_pass"], gates.format_report(v)
    assert v["summary"]["passed"] == ["E%d" % i for i in range(1, 10)]


def mut(path, value):
    r = copy.deepcopy(ideal())
    d = r
    for p in path[:-1]:
        d = d[p]
    d[path[-1]] = value
    return r


CASES = [
    ("E1", ("e1", "n_starts"), dict(folded=2, unfolded=1)),
    ("E1", ("e1", "seeds_recorded"), False),
    ("E1", ("e1", "windows"), [dict(z=5.0, ks=0.1)] * 10),
    ("E1", ("e1", "windows"), [dict(z=0.5, ks=0.5)] * 10),
    ("E1", ("e1", "windows"), [dict(z=0.5, ks=0.1)] * 8 + [dict(z=9.0, ks=0.9)] * 2),
    ("E2", ("e2", "burn_in_method"), "fixed_10_percent"),
    ("E2", ("e2", "windows"), [dict(drift_z=0.4, equilibrated=True)] * 9 + [dict(drift_z=2.5, equilibrated=True)]),
    ("E2", ("e2", "windows"), [dict(drift_z=0.4, equilibrated=False)] * 10),
    ("E3", ("e3", "windows"), [dict(ess=300.0, n_over_tau=300.0)] * 9 + [dict(ess=7.0, n_over_tau=7.0)]),
    ("E3", ("e3", "bins"), [dict(bin=0, thinned_count=3)] + [dict(bin=i, thinned_count=90) for i in range(1, 12)]),
    ("E4", ("e4", "plateau"), [True] * 9 + [False]),
    ("E4", ("e4", "dg_ci"), [dict(q_fold=0, width=3.1)]),
    ("E4", ("e4", "dg_ci"), [dict(q_fold=0, width=None)]),
    ("E5", ("e5", "half_dF_max"), 3.0),
    ("E5", ("e5", "seed_dF_max"), float("nan")),
    ("E5", ("e5", "wham_mbar_dG_diff"), 0.9),
    ("E5", ("e5", "wham_mbar_dG_diff"), None),
    ("E5", ("e5", "overlap_min"), 0.01),
    ("E6", ("e6", "q_fold_from_structure"), False),
    ("E6", ("e6", "scan"), dict(range=3.0, all_defined=True)),
    ("E6", ("e6", "scan"), dict(range=None, all_defined=False)),
    ("E7", ("e7", "committor"), dict(adequate=False, shots_ok=True)),
    ("E7", ("e7", "committor"), dict(adequate=True, shots_ok=False)),
    ("E8", ("e8", "swap"), dict(median=0.12, min=0.1)),
    ("E8", ("e8", "swap"), dict(median=0.35, min=0.01)),
    ("E8", ("e8", "round_trips"), dict(min=0, median=5)),
    ("E8", ("e8", "rule_ok"), False),
    ("E9", ("e9", "known_answer_reproduced"), False),
    ("E9", ("e9", "wrong_rule_detected"), False),
]


@pytest.mark.parametrize("gate,path,value", CASES)
def test_each_broken_input_fails_exactly_its_gate(gate, path, value):
    v = gates.evaluate_gates(mut(path, value))
    assert v[gate]["passed"] is False and v[gate]["reasons"]
    assert v["summary"]["failed"] == [gate]
    assert not v["summary"]["all_pass"]


def test_missing_input_is_not_evaluated_and_blocks_all_pass():
    r = ideal()
    del r["e7"]
    del r["e9"]
    v = gates.evaluate_gates(r)
    assert v["E7"]["passed"] is None and v["E9"]["passed"] is None
    assert v["summary"]["not_evaluated"] == ["E7", "E9"] and not v["summary"]["all_pass"]


def test_round_trip_median_rule_option_and_threshold_override():
    r = mut(("e8", "round_trips"), dict(min=0, median=5))
    assert gates.evaluate_gates(r, {"e8_round_trips_rule": "median"})["E8"]["passed"] is True
    assert gates.evaluate_gates(mut(("e2", "windows"), [dict(drift_z=2.0, equilibrated=True)] * 10), {"e2_drift_z_max": 3.0})["E2"]["passed"]
    with pytest.raises(KeyError):
        gates.evaluate_gates(ideal(), {"not_a_threshold": 1})


def test_bic_only_evidence_satisfies_e7_and_ffs_msm_variants():
    r = ideal()
    r["e7"] = dict(bic=dict(adequate=True))
    assert gates.evaluate_gates(r)["E7"]["passed"]
    r["e8"] = dict(method="ffs", n_flux_estimates=3, block_error_reported=True)
    assert gates.evaluate_gates(r)["E8"]["passed"]
    r["e8"] = dict(method="ffs", n_flux_estimates=1, block_error_reported=True)
    assert gates.evaluate_gates(r)["E8"]["passed"] is False
    r["e8"] = dict(method="msm", its_flat=True, ck_pass=False)
    assert gates.evaluate_gates(r)["E8"]["passed"] is False
    r["e8"] = dict(method="msm", its_flat=True, ck_pass=True)
    assert gates.evaluate_gates(r)["E8"]["passed"]
