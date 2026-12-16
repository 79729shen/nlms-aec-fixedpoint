import numpy as np
import pytest

from aec import nlms_float
from aec import metrics as M
from aec import signals as S

from .reference import nlms_float_reference


def _white_case(L, n, seed, noise_db=None):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 0.1
    h = S.synthetic_echo_path(L, delay_ms=0.25, seed=seed + 50)
    echo = np.convolve(x, h)[:n]
    d = echo.copy()
    v = None
    if noise_db is not None:
        v = rng.standard_normal(n) * np.sqrt(np.mean(echo**2)) * 10 ** (noise_db / 20)
        d = echo + v
    return x, d, h, v


@pytest.mark.parametrize("dtd", [None, 0.5])
def test_matches_sample_by_sample_reference(dtd):
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400) * 0.2
    d = np.convolve(x, rng.standard_normal(12) * 0.3)[:400] + rng.standard_normal(400) * 0.05
    r = nlms_float(x, d, 12, mu=0.7, delta=1e-3, dtd_threshold=dtd, hangover=5)
    e, y, w, frozen = nlms_float_reference(x, d, 12, 0.7, 1e-3, dtd, 5)
    assert np.allclose(r["e"], e, rtol=1e-9, atol=1e-12)
    assert np.allclose(r["y"], y, rtol=1e-9, atol=1e-12)
    assert np.allclose(r["w"], w, rtol=1e-9, atol=1e-12)
    assert list(r["frozen"]) == frozen
    if dtd is not None:
        assert 0 < r["frozen"].sum() < len(x)   # the detector path is really exercised


def test_residual_echo_step_matches_reference():
    rng = np.random.default_rng(8)
    L, D = 16, 4
    x = rng.standard_normal(600) * 0.2
    h = np.concatenate([np.zeros(D), rng.standard_normal(L - D) * 0.3])
    d = np.convolve(x, h)[:600] + rng.standard_normal(600) * 0.01
    d[300:400] += rng.standard_normal(100) * 0.3          # near-end burst
    kw = dict(delay_taps=D, mu_min=0.01, power_tau=40, warmup=150)
    r = nlms_float(x, d, L, mu=0.8, delta=1e-3, step_control="residual_echo", **kw)
    e, y, w, frozen = nlms_float_reference(x, d, L, 0.8, 1e-3, residual_echo_step=True, **kw)
    assert np.allclose(r["e"], e, rtol=1e-9, atol=1e-12)
    assert np.allclose(r["w"], w, rtol=1e-9, atol=1e-12)
    assert 0.01 <= r["step"].min() and r["step"].max() <= 0.8
    assert r["step"].min() < 0.05 and r["step"].max() > 0.5   # the step really varies


def test_residual_echo_step_converges_on_white_noise():
    L, D = 64, 8
    rng = np.random.default_rng(4)
    x = rng.standard_normal(20000) * 0.1
    h = np.concatenate([np.zeros(D), S.synthetic_echo_path(L - D, delay_ms=0.0625, seed=9)])
    d = np.convolve(x, h)[:20000] + rng.standard_normal(20000) * 1e-4
    r = nlms_float(x, d, L, step_control="residual_echo", delay_taps=D, h_true=h)
    assert r["mis_db"][-1] < -30


def test_identifies_the_echo_path_without_noise():
    x, d, h, _ = _white_case(L=32, n=6000, seed=1)
    r = nlms_float(x, d, 32, mu=0.5, delta=1e-12, h_true=h)
    assert M.misalignment_db(h, r["w"]) < -200
    assert r["mis_db"][-1] < -200


def test_convergence_rate_matches_theory_for_small_step():
    # Independence-assumption theory: misalignment falls by
    # 10*log10(1 - mu*(2-mu)/L) dB per sample for white input.
    L, mu = 128, 0.1
    theory = 10 * np.log10(1 - mu * (2 - mu) / L)
    slopes = []
    for seed in range(4):
        x, d, h, _ = _white_case(L, n=L * 150, seed=seed)
        mis = nlms_float(x, d, L, mu=mu, delta=1e-12, h_true=h, snapshot_every=1)["mis_db"]
        idx = np.where((mis < -10) & (mis > -80))[0]
        slopes.append(np.polyfit(idx, mis[idx], 1)[0])
    assert np.mean(slopes) / theory == pytest.approx(1.0, abs=0.05)


def test_steady_state_error_matches_theory():
    # With noise v, steady-state output power = noise power * 2/(2-mu).
    L, mu = 64, 0.2
    ratios = []
    for seed in range(3):
        x, d, h, v = _white_case(L, n=40000, seed=seed, noise_db=-30)
        e = nlms_float(x, d, L, mu=mu, delta=1e-12)["e"]
        ratios.append(M.power_ratio_db(e[20000:], v[20000:]))
    assert np.mean(ratios) == pytest.approx(10 * np.log10(2 / (2 - mu)), abs=0.1)


def test_mu_one_cancels_current_sample_exactly():
    # With mu = 1 and delta = 0 the updated filter reproduces d(n) exactly.
    rng = np.random.default_rng(5)
    x = rng.standard_normal(50)
    d = rng.standard_normal(50)
    L = 8
    for n in (10, 30, 49):
        r = nlms_float(x[: n + 1], d[: n + 1], L, mu=1.0, delta=0.0)
        xv = x[n - np.arange(L)]
        assert r["w"] @ xv == pytest.approx(d[n], abs=1e-12)


def test_geigel_freezes_for_the_hangover_period():
    n, L = 400, 8
    rng = np.random.default_rng(2)
    x = rng.uniform(-0.1, 0.1, n)
    d = 0.2 * x                      # |d| stays far below 0.5 * max|x|
    d[200] = 0.9                     # one near-end burst
    r = nlms_float(x, d, L, mu=0.5, dtd_threshold=0.5, hangover=40)
    assert not r["frozen"][L:200].any()
    assert r["frozen"][200:240].all()
    assert not r["frozen"][240:].any()


def test_freeze_mask_stops_adaptation():
    x, d, h, _ = _white_case(L=16, n=600, seed=4)
    mask = np.zeros(600, dtype=bool)
    mask[300:] = True
    full = nlms_float(x, d, 16, freeze_mask=mask)
    head = nlms_float(x[:300], d[:300], 16)
    assert np.array_equal(full["w"], head["w"])   # nothing changed after sample 300
    assert full["frozen"][300:].all() and not full["frozen"][:300].any()


def test_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        nlms_float(np.zeros(10), np.zeros(9), 4)
    with pytest.raises(ValueError):
        nlms_float(np.zeros(10), np.zeros(10), 4, step_control="other")
    with pytest.raises(ValueError):
        nlms_float(np.zeros(10), np.zeros(10), 4, step_control="residual_echo", delay_taps=4)
