import numpy as np
import pytest

from aec import metrics as M
from aec import nlms_float
from aec import signals as S
from aec.fdkf import fdkf
from aec.res import apply_gains, istft, res_gains, stft


@pytest.mark.parametrize("L,B", [(512, 128), (256, 64), (128, 128)])
def test_partitioned_filtering_equals_direct_convolution(L, B):
    # With adaptation off, overlap-save over P partitions must equal np.convolve.
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4000)
    h = rng.standard_normal(L) * 0.1
    r = fdkf(x, np.zeros_like(x), L=L, block=B, w_init=h, adapt=False)
    assert len(r["y"]) == len(x)
    assert np.max(np.abs(r["y"] - np.convolve(x, h)[: len(x)])) < 1e-10


def test_identifies_the_echo_path_on_white_noise():
    rng = np.random.default_rng(3)
    n = 16000 * 2
    x = rng.standard_normal(n) * 0.1
    h = S.synthetic_echo_path(512, seed=4)
    d = np.convolve(x, h)[:n] + rng.standard_normal(n) * 1e-5
    r = fdkf(x, d, h_true=h)
    assert np.interp(16000, r["mis_n"], r["mis_db"]) < -40


def test_stays_converged_through_a_strong_near_end_burst():
    # Far-end white noise; a near-end burst 10 dB above the echo from 2 s to 3 s.
    # Without a detector NLMS is pushed far off; the Kalman gain shrinks instead.
    rng = np.random.default_rng(5)
    n = 16000 * 4
    x = rng.standard_normal(n) * 0.1
    h = S.synthetic_echo_path(512, seed=6)
    echo = np.convolve(x, h)[:n]
    near = np.zeros(n)
    near[32000:48000] = rng.standard_normal(16000) * np.sqrt(np.mean(echo**2)) * 10 ** (10 / 20)
    d = echo + near + rng.standard_normal(n) * 1e-5
    k = fdkf(x, d, h_true=h)
    nl = nlms_float(x, d, 512, mu=0.5, h_true=h)

    def worst(r):
        m = (r["mis_n"] >= 32000) & (r["mis_n"] < 48000)
        return r["mis_db"][m].max()

    assert worst(k) < -15           # measured: about -20 dB (it was -49 dB before the burst)
    assert worst(nl) > worst(k) + 15 # measured: NLMS reaches about +6 dB


def test_stft_reconstructs_exactly():
    x = np.random.default_rng(0).standard_normal(10007)
    assert np.max(np.abs(istft(stft(x, 128), 128, len(x)) - x)) < 1e-12


def test_suppressor_leaves_the_signal_alone_without_far_end():
    rng = np.random.default_rng(2)
    e = rng.standard_normal(8000)
    x = np.zeros(8000)
    r = fdkf(x, e)
    G = res_gains(r["e"], x, r["P"], r["block"])
    assert np.all(G == 1.0)
    assert np.max(np.abs(apply_gains(r["e"], G, r["block"]) - r["e"])) < 1e-12


def test_suppressor_gains_are_bounded_and_linear():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(16000) * 0.1
    h = S.synthetic_echo_path(512, seed=2)
    d = np.convolve(x, h)[:16000]
    r = fdkf(x, d)
    G = res_gains(r["e"], x, r["P"], r["block"], g_min=0.1)
    assert G.min() >= 0.1 and G.max() <= 1.0 and G.min() < 0.5
    a, b = rng.standard_normal(16000), rng.standard_normal(16000)
    lhs = apply_gains(a + 2 * b, G, r["block"])
    rhs = apply_gains(a, G, r["block"]) + 2 * apply_gains(b, G, r["block"])
    assert np.max(np.abs(lhs - rhs)) < 1e-10


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        fdkf(np.zeros(1000), np.zeros(1000), L=500, block=128)
    with pytest.raises(ValueError):
        fdkf(np.zeros(1000), np.zeros(999))
