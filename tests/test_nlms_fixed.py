from pathlib import Path

import numpy as np
import pytest

from aec import nlms_fixed, nlms_float, to_q15
from aec.nlms_fixed import recip_q30
from aec import metrics as M
from aec import signals as S

from .reference import nlms_fixed_reference

GOLDEN = Path(__file__).parent / "golden" / "kat_v1.npz"


def _stimulus(seed, n, L, kind):
    rng = np.random.default_rng(seed)
    if kind == "normal":
        xf = rng.standard_normal(n) * 0.15
        h = rng.standard_normal(L) * 0.12
        df = np.convolve(xf, h)[:n] + rng.standard_normal(n) * 0.01
        df[n // 2 : n // 2 + 20] += 0.8          # near-end burst for the detector
        return to_q15(xf), to_q15(df)
    # Overdriven: a path with taps +1.9 / -1.9, which the coefficient range
    # [-1, 1) cannot represent.
    #   overdrive_clean : moderate input level, so d is not clipped and the
    #                     taps are driven into the coefficient limits.
    #   overdrive_noisy : full-scale input plus noise, so y and e saturate too.
    amp = 8000 if kind == "overdrive_clean" else 32768
    x = rng.integers(-amp, amp, n).astype(np.int64)
    x_prev = np.concatenate([[0], x[:-1]])
    d = np.round(1.9 * x - 1.9 * x_prev)
    if kind == "overdrive_noisy":
        d = d + rng.integers(-2000, 2001, n)
    return x.astype(np.int16), np.clip(d, -32768, 32767).astype(np.int16)


CASES = [
    # seed, n, L, mu_q15, F, delta_int, threshold_q15, hangover, kind
    (0, 500, 1, 16384, 15, 1 << 24, None, 0, "normal"),
    (1, 500, 8, 16384, 15, 1 << 24, None, 0, "normal"),
    (2, 500, 8, 32768, 20, 1 << 14, 16384, 12, "normal"),
    (3, 600, 33, 9830, 23, 1 << 24, 16384, 30, "normal"),
    (4, 600, 33, 16384, 31, 1 << 20, None, 0, "normal"),
    (5, 500, 16, 32768, 15, 1 << 14, None, 0, "overdrive_noisy"),
    (6, 500, 16, 32768, 31, 1 << 14, 32768, 1, "overdrive_noisy"),
    (7, 500, 5, 1, 27, 1 << 24, None, 0, "overdrive_noisy"),
    (8, 500, 2, 16384, 20, 1 << 14, None, 0, "overdrive_clean"),
    (9, 500, 4, 16384, 15, 1 << 24, None, 0, "overdrive_clean"),
]
DIVIDERS = ["exact", "recip", "shift"]


def _run_case(case, divider="exact"):
    seed, n, L, mu, F, delta, thr, hang, kind = case
    x, d = _stimulus(seed, n, L, kind)
    r = nlms_fixed(x, d, L, mu_q15=mu, coef_frac_bits=F, delta_int=delta,
                   dtd_threshold_q15=thr, hangover=hang, divider=divider)
    return x, d, r


@pytest.mark.parametrize("divider", DIVIDERS)
@pytest.mark.parametrize("case", CASES)
def test_bit_exact_against_independent_integer_reference(case, divider):
    seed, n, L, mu, F, delta, thr, hang, kind = case
    x, d, r = _run_case(case, divider)
    e, y, w, frozen = nlms_fixed_reference(x, d, L, mu, F, delta, thr, hang, divider)
    assert r["e"].tolist() == e
    assert r["y"].tolist() == y
    assert r["w"].tolist() == w
    assert r["frozen"].tolist() == frozen


def test_bit_exact_cases_cover_saturation_and_detector():
    # Guards the test above: its stimuli must really hit the limits and both
    # detector branches, otherwise that logic would be compared but never used.
    y_sat = e_sat = 0
    tap_at_max = tap_at_min = False
    for case in CASES:
        _, _, r = _run_case(case)
        F, thr, kind = case[4], case[6], case[8]
        if kind.startswith("overdrive"):
            y_sat += int(((r["y"] == 32767) | (r["y"] == -32768)).sum())
            e_sat += int(((r["e"] == 32767) | (r["e"] == -32768)).sum())
            tap_at_max |= bool((r["w"] == (1 << F) - 1).any())
            tap_at_min |= bool((r["w"] == -(1 << F)).any())
        if thr is not None:               # both branches used, not just touched
            assert 0.05 < r["frozen"].mean() < 0.95
    assert y_sat > 0 and e_sat > 0
    assert tap_at_max and tap_at_min      # both coefficient clamps were reached


def test_reciprocal_error_is_below_2e_3():
    rng = np.random.default_rng(0)
    dens = [int(v) for v in rng.integers(1 << 14, 1 << 52, 20000, dtype=np.int64)]
    dens += [(1 << j) + i * (1 << (j - 5)) for j in range(15, 50) for i in range(32)]
    dens += [(1 << j) - 1 for j in range(15, 50)]
    worst = 0.0
    for den in dens:
        r, k = recip_q30(den)
        worst = max(worst, abs(r * 2.0 ** -(14 + k) * den - 1.0))
    assert worst < 2e-3


def test_shift_divider_step_lies_between_half_and_full():
    x, d = _stimulus(1, 300, 8, "normal")
    full = nlms_fixed(x, d, 8, divider="exact")
    for den in (1 << 20, (1 << 21) - 1, 3 << 19, 12345678):
        from aec.nlms_fixed import _step_gain
        num = 1 << 50
        ratio = _step_gain(num, den, "shift") / (num / den)
        assert 0.5 <= ratio <= 1.0
    assert full["e"].dtype == np.int16


def test_peak_word_lengths_respect_the_worst_case_bound():
    x, d = _stimulus(3, 600, 33, "normal")
    for F in (15, 23, 31):
        r = nlms_fixed(x, d, 33, coef_frac_bits=F)
        bits = r["peak_bits"]
        # |acc| <= L * 2**15 * 2**F, so at most F + 16 + ceil(log2 L) bits with sign
        assert 2 <= bits["acc"] <= F + 16 + int(np.ceil(np.log2(33)))
        assert bits["g"] >= 2 and bits["update"] <= 63


def test_coefficients_saturate_instead_of_wrapping():
    # True echo path has a tap of 1.5, outside the coefficient range [-1, 1).
    rng = np.random.default_rng(9)
    x = to_q15(rng.standard_normal(4000) * 0.1)
    d = to_q15(1.5 * (x / 32768.0))
    F = 20
    r = nlms_fixed(x, d, 1, mu_q15=16384, coef_frac_bits=F)
    assert r["w"][0] == (1 << F) - 1


def test_golden_vector_regression():
    g = np.load(GOLDEN)
    for F in (15, 23):
        r = nlms_fixed(g["x"], g["d"], int(g["L"]), mu_q15=int(g["mu_q15"]), coef_frac_bits=F,
                       delta_int=int(g["delta_int"]), dtd_threshold_q15=int(g["thr_q15"]),
                       hangover=int(g["hangover"]))
        assert np.array_equal(r["e"], g[f"e_F{F}"])
        assert np.array_equal(r["w"], g[f"w_F{F}"])
        assert np.array_equal(r["frozen"], g["frozen"])


@pytest.fixture(scope="module")
def single_talk():
    sc = S.double_talk_scenario()
    a = sc["seg"]["double"][0]                    # first 6 s: far-end single talk
    xq, dq = to_q15(sc["x"][:a]), to_q15(sc["d"][:a])
    xf, df = xq / 32768.0, dq / 32768.0
    ref = nlms_float(xf, df, 512, dtd_threshold=0.5, hangover=960, h_true=sc["h"])
    return xq, dq, df, sc["h"], ref


def _fixed(single_talk, F):
    xq, dq, df, h, _ = single_talk
    r = nlms_fixed(xq, dq, 512, coef_frac_bits=F, dtd_threshold_q15=16384, hangover=960, h_true=h)
    return r, M.erle_db(df[-32000:], r["e"][-32000:] / 32768.0)


def test_long_coefficients_track_the_float_model(single_talk):
    _, _, df, _, ref = single_talk
    erle_float = M.erle_db(df[-32000:], ref["e"][-32000:])
    for F in (23, 31):
        r, erle = _fixed(single_talk, F)
        assert erle == pytest.approx(erle_float, abs=0.2)
        assert r["mis_db"][-1] == pytest.approx(ref["mis_db"][-1], abs=0.1)
        assert M.sqnr_db(ref["e"], r["e"] / 32768.0) > 38
        assert np.array_equal(r["frozen"], ref["frozen"])   # same detector decisions


def test_16_bit_coefficients_lose_erle(single_talk):
    # Stalling: updates smaller than half an LSB are rounded away.
    _, erle15 = _fixed(single_talk, 15)
    _, erle23 = _fixed(single_talk, 23)
    assert erle23 - erle15 > 5


def test_reciprocal_divider_matches_exact_division(single_talk):
    xq, dq, df, h, _ = single_talk
    out = {}
    for dv in DIVIDERS:
        r = nlms_fixed(xq, dq, 512, coef_frac_bits=23, dtd_threshold_q15=16384, hangover=960,
                       divider=dv)
        out[dv] = M.erle_db(df[-32000:], r["e"][-32000:] / 32768.0)
    assert out["recip"] == pytest.approx(out["exact"], abs=0.1)
    assert out["shift"] == pytest.approx(out["exact"], abs=0.5)


def test_outputs_are_int16(single_talk):
    r, _ = _fixed(single_talk, 19)
    assert r["e"].dtype == np.int16 and r["y"].dtype == np.int16


def test_input_validation():
    x = np.zeros(10, dtype=np.int16)
    with pytest.raises(TypeError):
        nlms_fixed(np.zeros(10), x, 4)
    with pytest.raises(ValueError):
        nlms_fixed(x, x, 4, coef_frac_bits=14)
    with pytest.raises(ValueError):
        nlms_fixed(x, x, 4, delta_int=100)
    with pytest.raises(ValueError):
        nlms_fixed(x, x[:5], 4)
    with pytest.raises(ValueError):
        nlms_fixed(x, x, 4, divider="other")
