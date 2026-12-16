"""Streaming canceller (aec/realtime.py): the behaviours a product depends on.

The device model: the far-end speech reaches the microphone after an unknown
latency, through a 512-tap path with a mild loudspeaker nonlinearity (tanh),
with the microphone 10 dB louder than the far end, plus noise at -65 dBFS.
"""

import numpy as np
import pytest

from aec import realtime as RT
from aec import signals as S

FS = 16000


def device(delay_s=0.25, gain_db=10.0, near=False, change_at_s=None, seed=1):
    x = S.set_rms_dbfs(S.load_clip("3436-172162-0000.wav"), -26.0)
    n = len(x)
    D = int(delay_s * FS)
    xs = np.concatenate([np.zeros(D), x[: n - D]])
    xin = np.tanh(3 * xs) / 3
    h = S.synthetic_echo_path(512, erl_db=-gain_db, decay_ms=20, seed=seed)
    echo = np.convolve(xin, h)[:n]
    if change_at_s is not None:
        h2 = S.synthetic_echo_path(512, erl_db=-gain_db, decay_ms=20, seed=seed + 50)
        c = int(change_at_s * FS)
        echo[c:] = np.convolve(xin, h2)[c:n]
    d = echo + S.white_noise(n, -65, seed + 7)
    nr = np.zeros(n)
    if near:
        v = S.set_rms_dbfs(S.load_clip("LJ001-0005.wav"), -26.0 + gain_db - 10)
        a = 6 * FS
        m = min(len(v), n - a - FS)
        nr[a:a + m] = v[:m]
        d = d + nr
    return x, d, nr


def erle(d, e, sl):
    return 10 * np.log10(np.sum(d[sl] ** 2) / np.sum(e[sl] ** 2))


@pytest.mark.parametrize("delay_s", [0.02, 0.25, 0.7])
def test_finds_the_device_latency_and_cancels(delay_s):
    x, d, _ = device(delay_s=delay_s)
    e, ec = RT.run(x, d)
    true_peak = int(delay_s * FS) + 32                 # the path starts 2 ms after the latency
    assert abs(ec.delay_est.delay - true_peak) <= 64
    assert ec.lock_block * 128 / FS < 2.5
    sl = slice(len(d) // 2, len(d))
    assert erle(d, e, sl) > 30


def test_near_zero_latency_does_not_trigger_re_alignment():
    # Regression: a device whose loopback is almost in sync with the microphone
    # (delay below 1 ms) once made the canceller re-align, and reset, every block.
    x = S.set_rms_dbfs(S.load_clip("3436-172162-0000.wav"), -26.0)
    rng = np.random.default_rng(3)
    h = np.zeros(256)
    h[0] = 2.0
    h[1:] = rng.standard_normal(255) * 0.2 * np.exp(-np.arange(255) / 40)
    d = np.convolve(x, h)[: len(x)] + S.white_noise(len(x), -65, 9)
    e, ec = RT.run(x, d)
    assert ec.delay_est.delay < 16
    assert ec.realigns == 0
    assert erle(d, e, slice(len(d) // 2, len(d))) > 30


def test_no_echo_never_locks_and_passes_the_microphone_unchanged():
    x = S.set_rms_dbfs(S.load_clip("3436-172162-0000.wav"), -26.0)
    v = S.set_rms_dbfs(S.load_clip("LJ001-0005.wav"), -30.0)
    m = min(len(x), len(v))
    e, ec = RT.run(x[:m], v[:m])
    assert ec.delay_est.delay is None
    assert np.array_equal(e, v[:m])


@pytest.mark.parametrize("gain_db", [10.0, 20.0])
def test_independent_of_device_gain(gain_db):
    # the Kalman uncertainty is scaled from the measured levels, not a fixed p0
    x, d, _ = device(gain_db=gain_db)
    _, ec = RT.run(x, d)
    el, _ = RT.run(x, d, use_res=False)
    sl = slice(len(d) // 2, len(d))
    assert erle(d, el, sl) > 15


def test_microphone_mute_does_not_freeze_the_filter():
    # Regression: with the microphone muted while the far end plays, a plain
    # Kalman filter becomes certain the echo is zero and never adapts again
    # (seen on real recordings that start with digital silence).
    x, d, _ = device()
    d[3 * FS:4 * FS] = 0.0
    after = slice(5 * FS, 9 * FS)
    el, _ = RT.run(x, d, use_res=False)
    plain, _ = RT.run(x, d, use_res=False, linear_kw=dict(p_floor=0.0, shadow=False))
    assert erle(d, el, after) > 15
    assert abs(erle(d, plain, after)) < 1          # the failure the floor and the shadow fix


def test_recovers_from_an_echo_path_change_within_a_second():
    x, d, _ = device(change_at_s=8.0)
    e, ec = RT.run(x, d)
    assert ec.aec.copies_to_main > 0
    assert erle(d, e, slice(9 * FS, 12 * FS)) > 30
    assert ec.realigns == 0                         # a new peak inside the filter needs no re-alignment


def test_keeps_the_near_end_talker_in_double_talk():
    x, d, nr = device(near=True)
    e, _ = RT.run(x, d)
    dt = slice(6 * FS, 9 * FS)
    level = 10 * np.log10(np.sum(e[dt] ** 2) / np.sum(nr[dt] ** 2))
    assert -4 < level < 1
    assert np.corrcoef(e[dt], nr[dt])[0, 1] > 0.85
    end = np.flatnonzero(nr)[-1] + FS
    assert erle(d, e, slice(end, len(d))) > 30


def test_float32_matches_float64():
    x, d, _ = device()
    e64, _ = RT.run(x, d)
    e32, ec = RT.run(x, d, dtype="float32")
    assert ec.aec.W.dtype == np.complex64 and ec.res.win.dtype == np.float32
    assert 10 * np.log10(np.sum((e64 - e32) ** 2) / np.sum(e64 ** 2)) < -60


def test_block_interface_and_odd_lengths():
    x, d, _ = device()
    n = len(d) - 77                                  # not a multiple of the block
    e, _ = RT.run(x[:n], d[:n])
    assert e.shape == (n,)
    ec = RT.EchoCanceller()
    out = ec.process(np.zeros(128), np.ones(128))
    assert out.shape == (128,)
    assert np.all(out == 0)                          # one block of processing delay
    assert np.all(ec.process(np.zeros(128), np.zeros(128)) == 1)


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        RT.FDKF(L=500, B=128)
    with pytest.raises(ValueError):
        RT.EchoCanceller(linear="lms")
