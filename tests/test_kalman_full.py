import numpy as np
import pytest

from aec import nlms_float
from aec import signals as S
from aec.kalman_full import kalman_full

L = 64
P0 = 0.1 / L          # mean-square size of a coefficient: path gain (-10 dB) / L


def _mis_db(w, h):
    return 20 * np.log10(np.linalg.norm(h - w) / np.linalg.norm(h))


def _case(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 0.1
    h = S.synthetic_echo_path(L, delay_ms=0.25, decay_ms=1.0, seed=seed + 1)
    return rng, x, h, np.convolve(x, h)[:n]


def test_output_is_microphone_minus_echo_estimate():
    rng, x, h, echo = _case(2000, 1)
    d = echo + rng.standard_normal(len(x)) * 1e-4
    r = kalman_full(x, d, L=L, p0=P0)
    assert len(r["e"]) == len(r["y"]) == len(x)
    assert np.allclose(r["e"], d - r["y"])


def test_identifies_the_echo_path_on_white_noise():
    rng, x, h, echo = _case(8000, 2)
    d = echo + rng.standard_normal(len(x)) * 1e-5
    r = kalman_full(x, d, L=L, p0=P0, h_true=h)
    assert r["mis_db"][-1] < -60
    assert _mis_db(r["w"], h) < -60
    assert r["resets"] == []


def test_converges_far_below_nlms_in_noise():
    # Same data, same noise: least squares averages the noise away, NLMS with
    # a fixed step keeps following it.
    rng, x, h, echo = _case(16000, 3)
    d = echo + rng.standard_normal(len(x)) * 1e-3
    full = kalman_full(x, d, L=L, p0=P0, h_true=h)
    nlms = nlms_float(x, d, L, mu=0.5, h_true=h)
    assert full["mis_db"][-1] < nlms["mis_db"][-1] - 15


def test_near_end_burst_does_not_disturb_the_filter():
    rng, x, h, echo = _case(16000, 4)
    d = echo + rng.standard_normal(len(x)) * 1e-4
    d[6000:10000] += rng.standard_normal(4000) * 0.05      # louder than the echo
    r = kalman_full(x, d, L=L, p0=P0, h_true=h)
    n, mis = r["mis_n"], r["mis_db"]
    before = mis[n < 6000][-1]
    assert before < -40
    assert mis[(n >= 6000) & (n < 10000)].max() < before + 3
    assert r["resets"] == []                                # not mistaken for a path change
    # without any protection the same burst throws NLMS far off
    nlms = nlms_float(x, d, L, mu=0.5, h_true=h)
    assert nlms["mis_db"][(nlms["mis_n"] >= 6000) & (nlms["mis_n"] < 10000)].max() > -10


def _path_change_case():
    rng, x, h1, echo1 = _case(24000, 5)
    h2 = S.synthetic_echo_path(L, delay_ms=0.5, decay_ms=1.5, seed=99)
    echo = np.concatenate([echo1[:12000], np.convolve(x, h2)[12000:len(x)]])
    return x, echo + rng.standard_normal(len(x)) * 1e-4, h2


def test_shadow_filter_restarts_the_kalman_filter_after_a_path_change():
    x, d, h2 = _path_change_case()
    r = kalman_full(x, d, L=L, p0=P0)
    assert len(r["resets"]) == 1                                    # one restart, not a series
    assert 12000 < r["resets"][0] < 12000 + 8000                    # noticed within 0.5 s
    assert _mis_db(r["w"], h2) < -40


def test_without_the_shadow_filter_a_path_change_is_not_followed():
    x, d, h2 = _path_change_case()
    r = kalman_full(x, d, L=L, p0=P0, shadow_mu=None)
    assert r["resets"] == []
    assert _mis_db(r["w"], h2) > -10


def test_rejects_bad_arguments():
    x = np.zeros(10)
    with pytest.raises(ValueError):
        kalman_full(x, np.zeros(11))
    with pytest.raises(ValueError):
        kalman_full(x, x, p0=0.0)
    with pytest.raises(ValueError):
        kalman_full(x, x, q=-1.0)
