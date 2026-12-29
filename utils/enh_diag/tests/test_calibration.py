"""Null calibration of single diagnostics on stationary data (type-I behaviour).  These tests MEASURE and bound the
false-reject rates that PROTOCOL_diag.md (Amendments) quotes; they are not detection tests."""
import numpy as np

from conftest import ar1
from enh_diag import markov, toy
from enh_diag import timeseries as ts


def test_plan_literal_drift_threshold_rejects_about_a_third_of_stationary_windows():
    z = np.array([ts.drift_test(ar1(5000, 0.7, s))["drift_z"] for s in range(200)])
    assert 0.55 < np.mean(z <= 1.0) < 0.80          # z <= 1 is a one-sigma cut: ~68 % of stationary windows pass
    assert np.mean(z <= 3.0) >= 0.97


def test_chodera_rarely_reports_no_equilibration_on_stationary_series():
    r = [ts.detect_equilibration(ar1(4000, 0.8, s)) for s in range(60)]
    assert np.mean([x.at_limit for x in r]) <= 0.05
    assert np.median([x.t0 for x in r]) < 0.05 * 4000


def test_block_plateau_false_reject_rate_is_small():
    f = np.mean([not ts.block_average(ar1(4000, 0.8, s)).plateau for s in range(100)])
    assert f <= 0.05


def test_two_sided_null_per_window_agreement():
    ok = []
    for s in range(40):
        t = ts.two_sided_test([ar1(2000, 0.8, s), ar1(2000, 0.8, 100 + s)], [ar1(2000, 0.8, 200 + s), ar1(2000, 0.8, 300 + s)])
        ok.append(t["z_ok"] and t["ks_ok"])
    assert 0.8 <= np.mean(ok) <= 1.0        # z <= 2 passes ~92-95 % of correct windows: 'all of 9 windows' passes ~50 %


def test_ks_threshold_is_resolvable_at_ess_of_about_70():
    d = [ts.ks_distance(ar1(500, 0.8, s), ar1(500, 0.8, 5000 + s)) for s in range(100)]
    assert np.mean(np.array(d) <= 0.2) >= 0.9


def test_detailed_balance_and_ck_screens_have_low_type_one_rate():
    T, _ = toy.random_reversible_chain(6, 1)
    flags = [markov.detailed_balance_residual(markov.count_matrix(toy.simulate_chain(T, 30000, s), 1, 6))["violated"] for s in range(40)]
    assert np.mean(flags) <= 0.05
    ck = [markov.chapman_kolmogorov(toy.simulate_chain(T, 30000, s), 1, 6)["passed"] for s in range(30)]
    assert np.mean(ck) >= 0.9


def test_detailed_balance_is_vacuous_for_a_one_dimensional_chain():
    """On a line every link is crossed alternately up and down, so the count matrix is symmetric whatever the rates:
    the screen can only detect cycles (documented limitation, not a bug)."""
    skew = np.array([[0.6, 0.4, 0, 0, 0], [0.1, 0.5, 0.4, 0, 0], [0, 0.1, 0.5, 0.4, 0], [0, 0, 0.1, 0.5, 0.4], [0, 0, 0, 0.1, 0.9]])
    r = markov.detailed_balance_residual(markov.count_matrix(toy.simulate_chain(skew, 50000, 1), 1, 5))
    assert not r["violated"]          # strongly asymmetric rates, still in detailed balance with its own stationary law


def test_swap_rule_check_false_alarm_rate_on_correct_runs():
    from enh_diag import exchange as ex
    well = toy.DoubleWell(v0=6.0)
    centers = np.arange(-1.6, 1.601, 0.2)
    bad = 0
    for s in range(8):
        log, _ = toy.window_exchange(well, centers, 20.0, 1500, 30, seed=40 + s)
        bad += not ex.swap_rule_check(log, toy.harmonic_u(centers, 20.0), burn=100)["rule_ok"]
    assert bad == 0
