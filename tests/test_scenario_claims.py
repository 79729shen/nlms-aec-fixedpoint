"""Regression checks for the statements made in the README.

Each assertion mirrors one sentence of the write-up, with a margin, so the
text cannot drift away from what the code produces.
"""

import numpy as np
import pytest

from aec import metrics as M
from aec import nlms_float, to_q15
from aec import signals as S
from aec.fdkf import fdkf
from aec.kalman_full import kalman_full
from aec.res import apply_gains, res_gains

FS = S.FS


def _run_all(sc):
    a, b = sc["seg"]["double"]
    xf, df = to_q15(sc["x"]) / 32768.0, to_q15(sc["d"]) / 32768.0
    oracle = np.zeros(len(xf), dtype=bool)
    oracle[a:b] = True
    kw = dict(L=512, mu=0.5, h_true=sc["h"])
    return sc, df, {
        "none": nlms_float(xf, df, **kw),
        "geigel": nlms_float(xf, df, dtd_threshold=0.5, hangover=960, **kw),
        "residual_echo": nlms_float(xf, df, step_control="residual_echo", **kw),
        "ideal": nlms_float(xf, df, freeze_mask=oracle, **kw),
        "kalman": fdkf(xf, df, h_true=sc["h"]),
        "kalman_full": kalman_full(xf, df, h_true=sc["h"]),
    }


@pytest.fixture(scope="module")
def runs():
    return _run_all(S.double_talk_scenario())


@pytest.fixture(scope="module")
def runs_b():
    return _run_all(S.double_talk_scenario(**S.SCENARIO_B))


def _worst_mis_in_double_talk(sc, r):
    a, b = sc["seg"]["double"]
    return r["mis_db"][(r["mis_n"] >= a) & (r["mis_n"] < b)].max()


def _echo_reduction(sc, r, sl):
    return M.echo_reduction_db(sc["echo"][sl], r["y"][sl])


def test_single_talk_cancellation_exceeds_30_db(runs):
    sc, df, r = runs
    a = sc["seg"]["double"][0]
    st = slice(a - 2 * FS, a)
    assert M.erle_db(df[st], r["geigel"]["e"][st]) > 30
    assert _echo_reduction(sc, r["geigel"], st) > 30


def test_without_detector_the_filter_diverges(runs):
    sc, _, r = runs
    assert _worst_mis_in_double_talk(sc, r["none"]) > 10      # worse than an all-zero filter


def test_geigel_bounds_divergence_but_does_not_cancel_in_double_talk(runs):
    sc, _, r = runs
    a, b = sc["seg"]["double"]
    assert _worst_mis_in_double_talk(sc, r["geigel"]) < 0
    assert _worst_mis_in_double_talk(sc, r["none"]) - _worst_mis_in_double_talk(sc, r["geigel"]) > 20
    assert _echo_reduction(sc, r["geigel"], slice(a, b)) < 0   # the honest negative result


def test_ideal_detector_shows_the_headroom(runs):
    sc, _, r = runs
    a, b = sc["seg"]["double"]
    assert _echo_reduction(sc, r["ideal"], slice(a, b)) > 25
    assert _worst_mis_in_double_talk(sc, r["ideal"]) < -15


def test_filter_reconverges_after_double_talk(runs):
    sc, _, r = runs
    end = slice(len(sc["x"]) - 2 * FS, len(sc["x"]))
    assert _echo_reduction(sc, r["geigel"], end) > 15
    assert r["geigel"]["mis_db"][-1] < -15


@pytest.mark.parametrize("which", ["runs", "runs_b"])
def test_residual_echo_step_beats_geigel_in_double_talk(which, request):
    # holds on scenario A (where the settings were chosen) and on hold-out B
    sc, _, r = request.getfixturevalue(which)
    a, b = sc["seg"]["double"]
    dt = slice(a, b)
    er_vss = _echo_reduction(sc, r["residual_echo"], dt)
    assert er_vss - _echo_reduction(sc, r["geigel"], dt) > 3
    assert _echo_reduction(sc, r["ideal"], dt) - er_vss > 15      # still far from the bound
    step = r["residual_echo"]["step"]
    assert step[a:b].mean() < 0.5 * step[:a].mean()             # the step shrinks in double-talk


@pytest.mark.parametrize("which", ["runs", "runs_b"])
def test_kalman_with_suppression_handles_double_talk(which, request):
    # Same claims on scenario A (settings chosen there) and on hold-out B.
    sc, _, r = request.getfixturevalue(which)
    a, b = sc["seg"]["double"]
    dt, st = slice(a, b), slice(a - 2 * FS, a)
    k = r["kalman"]
    er_kalman = _echo_reduction(sc, k, dt)
    assert er_kalman > 20                                            # measured: about 26 dB (A), 25 dB (B)
    assert er_kalman - _echo_reduction(sc, r["residual_echo"], dt) > 15
    G = res_gains(k["e"], to_q15(sc["x"]) / 32768.0, k["P"], k["block"])
    left = apply_gains(sc["echo"] - k["y"], G, k["block"])
    near_out = apply_gains(sc["near"], G, k["block"])
    assert M.power_ratio_db(sc["echo"][dt], left[dt]) > er_kalman + 1     # suppression adds on top
    assert M.power_ratio_db(sc["echo"][st], left[st]) > 35                # single-talk, with suppression
    assert M.sqnr_db(sc["near"][dt], near_out[dt]) > 30                   # near-end barely touched


@pytest.mark.parametrize("which", ["runs", "runs_b"])
def test_full_covariance_kalman_cancels_far_deeper(which, request):
    # Same claims on scenario A (settings chosen there) and on hold-out B.
    sc, _, r = request.getfixturevalue(which)
    a, b = sc["seg"]["double"]
    dt, st = slice(a, b), slice(a - 2 * FS, a)
    k = r["kalman_full"]
    er = _echo_reduction(sc, k, dt)
    assert er > 45                                                   # measured: about 56 dB (A), 53 dB (B)
    assert er - _echo_reduction(sc, r["ideal"], dt) > 15             # far beyond NLMS with a perfect detector
    assert er - _echo_reduction(sc, r["kalman"], dt) > 20            # and beyond the diagonal Kalman filter
    assert _echo_reduction(sc, k, st) > 45
    # double-talk does not move the coefficients
    before = k["mis_db"][k["mis_n"] < a][-1]
    assert before < -15
    assert _worst_mis_in_double_talk(sc, k) < before + 0.5
    # the shadow filter must not mistake double-talk for a path change
    assert k["resets"] == []
    assert k["max_run"] < 800                                        # a restart needs 1600
