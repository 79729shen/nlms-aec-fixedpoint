import numpy as np
import pytest

from aec import metrics as M
from aec import signals as S
from aec import to_q15


def test_power_ratio_known_values():
    a = np.ones(100)
    assert M.power_ratio_db(10 * a, a) == pytest.approx(20.0, abs=1e-9)
    assert M.erle_db(a, 0.1 * a) == pytest.approx(20.0, abs=1e-9)
    assert M.sqnr_db(a, 0.99 * a) == pytest.approx(40.0, abs=1e-9)


def test_echo_reduction_uses_known_echo():
    rng = np.random.default_rng(0)
    echo = rng.standard_normal(1000)
    assert M.echo_reduction_db(echo, 0.9 * echo) == pytest.approx(20.0, abs=1e-9)
    assert M.echo_reduction_db(echo, np.zeros(1000)) == pytest.approx(0.0, abs=1e-9)


def test_misalignment():
    h = np.array([0.0, 1.0, -0.5])
    assert M.misalignment_db(h, np.zeros(3)) == pytest.approx(0.0, abs=1e-9)
    assert M.misalignment_db(h, h) < -200
    # shorter estimate is zero-padded: the missing tap counts as error
    assert M.misalignment_db(h, h[:2]) == pytest.approx(20 * np.log10(0.5 / np.linalg.norm(h)), abs=1e-9)


def test_windowed_ratio_marks_silence_as_nan():
    num = np.concatenate([np.ones(100), np.zeros(100)])
    den = 0.1 * np.ones(200)
    centres, r = M.windowed_ratio_db(num, den, win=100, hop=100, min_num_power=1e-6)
    assert list(centres) == [50, 150]
    assert r[0] == pytest.approx(20.0, abs=1e-9) and np.isnan(r[1])


def test_to_q15_rounds_and_saturates():
    q = to_q15([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, 1.4 / 32768, 1.6 / 32768])
    assert q.dtype == np.int16
    assert list(q) == [0, 16384, -16384, 32767, -32768, 32767, 1, 2]


def test_synthetic_echo_path_gain_and_delay():
    h = S.synthetic_echo_path(512, erl_db=10.0)
    assert 10 * np.log10(np.sum(h**2)) == pytest.approx(-10.0, abs=1e-9)
    assert np.all(h[:32] == 0) and h[32] != 0   # 2 ms bulk delay at 16 kHz


def test_double_talk_scenario_is_consistent():
    sc = S.double_talk_scenario()
    a, b = sc["seg"]["double"]
    N = len(sc["x"])
    assert sc["seg"]["single_1"] == (0, a) and sc["seg"]["single_2"] == (b, N)
    assert np.allclose(sc["d"], sc["echo"] + sc["near"] + sc["noise"])
    assert np.all(sc["near"][:a] == 0) and np.all(sc["near"][b:] == 0)
    assert np.allclose(sc["echo"], np.convolve(sc["x"], sc["h"])[:N])
    assert 10 * np.log10(np.mean(sc["x"] ** 2)) == pytest.approx(-26.0, abs=1e-6)
    assert M.power_ratio_db(sc["echo"], sc["noise"]) == pytest.approx(35.0, abs=0.1)
    assert max(np.abs(sc["x"]).max(), np.abs(sc["d"]).max()) < 1.0
