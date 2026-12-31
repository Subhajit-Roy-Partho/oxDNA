"""Replay of the R1 earlier-run umbrella data (12 sets) through the diagnostics and the gate evaluator.

Expectations were written in PROTOCOL_diag.md section 4 before the replay was run.  Needs the R1 data
(see replay.py); skipped when they are absent."""
import numpy as np
import pytest

from enh_diag import exchange as ex
from enh_diag import freeenergy as fe
from enh_diag import replay

pytestmark = pytest.mark.skipif(not replay.available(), reason="R1 umbrella data not found (set ENH_DIAG_R1_DIR)")

SETS = [("%s_%s%d" % (c, s, r)) for c in replay.CELLS for s in ("native", "unfolded") for r in (1, 2)]


@pytest.fixture(scope="module")
def r1():
    return replay.r1_json()["sets"]


@pytest.fixture(scope="module")
def result():
    return replay.replay(n_boot=30)


def _wham_dg(name, q_fold, start_frac=0.1):
    log, m = replay.load_set(name)
    nb = log.n_blocks
    q = log.x[int(nb * start_frac):].astype(int)
    n_bins = m["n_ref"] + 1
    C = np.array([np.bincount(q[:, w], minlength=n_bins) for w in range(q.shape[1])], float)
    u = fe.harmonic_bias(m["centers"], m["kappas"], np.arange(n_bins))
    w = fe.wham(C, u)
    mb, occ = fe.mbar_from_histograms(C, u)
    pm = np.zeros(n_bins)
    pm[occ] = mb.unbiased_weights()
    return fe.delta_g(w.p, np.arange(n_bins), q_fold), fe.delta_g(pm, np.arange(n_bins), q_fold), w


def test_own_wham_reproduces_r1_delta_g_on_all_12_sets(r1):
    n_defined = 0
    for name in SETS:
        ref = r1[name]["delta_g_fold_kT"]
        dg, dg_m, w = _wham_dg(name, r1[name]["q_fold"])
        assert w.info.converged and w.info.connected
        if ref is None:
            assert dg is None and dg_m is None, name
        else:
            n_defined += 1
            assert abs(dg - ref) < 2e-3, (name, dg, ref)
            assert abs(dg_m - ref) < 2e-3, (name, dg_m, ref)       # MBAR (independent code path) too
    assert n_defined == 8


def test_swap_acceptance_reconstruction_equals_r1_stats():
    import json
    for name in SETS:
        log, _ = replay.load_set(name)
        st = json.loads((replay.r1_dir() / "umb" / name / "stats.json").read_text())["swap_acceptance"]
        rec = ex.swap_acceptance(log, 0)["per_pair"]
        assert np.max(np.abs(np.array(rec) - np.array(st))) < 2e-5, name


def test_label_space_round_trips_are_a_burn_in_artefact():
    """R1 section 4: end-to-end window traversals over all blocks vs after block 4000 (506/2, 383/4, 1225/5, 58/2, 68/3).
    All-block counts are reproduced exactly; our post-burn counting starts the excursion after the burn-in, so it is
    never larger than R1's."""
    r1_numbers = {"1KIS_stock_unfolded1": (506, 2), "1KIS_stock_unfolded2": (383, 4), "1KIS_v11_unfolded2": (1225, 5),
                  "1L2X_v11_unfolded1": (58, 2), "1L2X_v11_unfolded2": (68, 3)}
    for name, (n_all, n_post) in r1_numbers.items():
        log, _ = replay.load_set(name)
        a = ex.round_trips_label(log, 0)["traversals_total"]
        b = ex.round_trips_label(log, 4000)["traversals_total"]
        assert a == n_all, name
        assert b <= n_post and b < 0.02 * a, name


def test_coordinate_space_round_trips_are_zero_where_r1_reports_zero(result, r1):
    for name in SETS:
        log, _ = replay.load_set(name)
        qf = r1[name]["q_fold"]
        t = ex.round_trips_coordinate(log, 2, qf, 0)
        assert t["min"] == 0, name                                   # no replica ever completes a trip, in any set
        if name.startswith("1KIS"):
            assert sum(t["per_replica"]) == 0, name                   # R1: Q-space trips are 0 in all 1KIS sets
        if name.startswith("1L2X") and "native" in name:
            assert sum(t["per_replica"]) == 0, name
    t1 = ex.round_trips_coordinate(replay.load_set("1L2X_v11_unfolded1")[0], 2, 11, 0)
    t2 = ex.round_trips_coordinate(replay.load_set("1L2X_v11_unfolded2")[0], 2, 11, 0)
    assert 0 < sum(t1["per_replica"]) <= 5 and 0 < sum(t2["per_replica"]) <= 5


def test_every_set_fails_for_the_right_reasons(result):
    n_ess_low = 0
    for cname, cell in result.items():
        assert not cell["cell"]["converged"]
        for lab, s in cell["sets"].items():
            v = s["verdict"]
            name = "%s_%s" % (cname, lab)
            assert not v["summary"]["all_pass"], name
            # failures that the old gates did not catch, plus the ones they did
            for g in ("E1", "E3", "E6", "E8"):
                assert v[g]["passed"] is False, (name, g, v[g]["reasons"])
            e8 = s["results"]["e8"]
            assert e8["round_trips"]["min"] == 0 and e8["swap"]["median"] < 0.6
            assert e8["rule_ok"] is True                             # the swap rule itself was correct (R1 section 2)
            ess_min = min(s["details"]["ess_per_window"])
            n_ess_low += ess_min < 20
    assert n_ess_low >= 9                                            # R1: ESS ~ 7-16 in stuck windows of 11 of 12 sets


def test_burn_in_artefact_of_the_old_g2_gate(result):
    for name in ("1KIS_stock_unfolded1", "1KIS_stock_unfolded2", "1KIS_v11_unfolded2", "1L2X_v11_unfolded1", "1L2X_v11_unfolded2"):
        cname, lab = name.rsplit("_", 1)
        rt = result[cname]["sets"][lab]["results"]["e8"]["round_trips"]
        assert rt["label_space_all_blocks_total"] >= 20                # old G2: passes on the all-block count
        assert rt["label_space_post_burn_total"] == 0                  # nothing survives the burn-in (plan E8, coordinate space)


def test_delta_g_threshold_dependence(result):
    for cname, cell in result.items():
        for lab, s in cell["sets"].items():
            sc = s["results"]["e6"]["scan"]
            if "native" in lab:
                assert sc["all_defined"] and sc["range"] > 4.0, (cname, lab, sc)      # R1: -11.7 .. +2.7 kT over q_fold
            if cname.startswith("1KIS") and "unfolded" in lab:
                assert not sc["all_defined"], (cname, lab)             # P(Q >= q_fold) = 0: no delta-G at all
            assert s["results"]["e6"]["q_fold_from_structure"] is False


def test_stuck_windows_have_essentially_one_sample(result):
    s = result["1KIS_v11"]["sets"]
    for lab in ("unfolded1", "unfolded2"):
        ess = s[lab]["details"]["ess_per_window"]
        assert min(ess) <= 1.5                                         # a window pinned at one Q value: ESS = 1
    stock = result["1KIS_stock"]["sets"]
    for lab in ("unfolded1", "unfolded2"):
        assert min(stock[lab]["details"]["ess_per_window"]) < 15


def test_two_sided_disagreement_in_every_cell(result):
    for cname, cell in result.items():
        s = next(iter(cell["sets"].values()))
        e1 = s["results"]["e1"]
        agree = [w["z"] <= 2 and w["ks"] <= 0.2 for w in e1["windows"]]
        assert np.mean(agree) < 0.5, cname                              # R1: native vs unfolded windows differ by > 2 Q
