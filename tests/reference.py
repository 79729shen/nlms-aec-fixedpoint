"""Independent reference implementations used only by the tests.

They are written sample by sample with plain Python lists (and exact Python
integers / fractions for the fixed-point one), in a different style from the
vectorised models in aec/: newest-first delay line, input power recomputed
from scratch every sample, rounding expressed with floor() of exact fractions.
Agreement between the two styles is what the bit-exact tests check.
"""

from fractions import Fraction
from math import exp, floor

Q15 = 32768
G = 30


def nlms_float_reference(x, d, L, mu, delta, dtd_threshold=None, hangover=0,
                         residual_echo_step=False, delay_taps=32, mu_min=0.001, power_tau=320,
                         warmup=8000):
    x = [float(v) for v in x]
    d = [float(v) for v in d]
    w = [0.0] * L          # w[k] multiplies x(n-k)
    buf = [0.0] * L        # buf[k] = x(n-k)
    e_out, y_out, frozen = [], [], []
    hang = 0
    lam = exp(-1.0 / power_tau)
    e_pow = 0.0
    for n in range(len(x)):
        buf = [x[n]] + buf[:-1]
        y = sum(w[k] * buf[k] for k in range(L))
        e = d[n] - y
        p = sum(v * v for v in buf)
        step = mu
        if residual_echo_step:
            e_pow = lam * e_pow + (1 - lam) * e * e
            dist = L / delay_taps * sum(w[k] * w[k] for k in range(delay_taps))
            if n >= warmup and e_pow > 0:
                step = min(mu, max(mu_min, (p / L) * dist / e_pow))
        adapt = True
        if dtd_threshold is not None:
            if abs(d[n]) > dtd_threshold * max(abs(v) for v in buf):
                hang = hangover
            if hang > 0:
                adapt = False
                hang -= 1
        if adapt:
            for k in range(L):
                w[k] += step * e * buf[k] / (p + delta)
        e_out.append(e)
        y_out.append(y)
        frozen.append(not adapt)
    return e_out, y_out, w, frozen


def _sat16(v):
    return max(-Q15, min(Q15 - 1, v))


def _round_half_up(num, den):
    """floor(num/den + 1/2) with exact rational arithmetic (den > 0)."""
    return floor(Fraction(num, den) + Fraction(1, 2))


def _recip_table():
    # 2**30 / m at the middle of each of 16 mantissa intervals, rounded
    return [_round_half_up(2**30, 2**15 + (2 * i + 1) * 2**10) for i in range(16)]


def _gain(num, den, divider):
    if divider == "exact":
        return _round_half_up(num, den)
    k = den.bit_length()
    if divider == "shift":
        return _round_half_up(num, 2**k)
    # "recip": 16-bit mantissa, table lookup, one Newton-Raphson step
    m = den // 2 ** (k - 16) if k > 16 else den * 2 ** (16 - k)
    r0 = _recip_table()[(m // 2**11) % 16]
    r1 = _round_half_up(r0 * (2**31 - m * r0), 2**30)
    return _round_half_up(num * r1, 2 ** (14 + k))


def nlms_fixed_reference(x, d, L, mu_q15, F, delta_int, dtd_threshold_q15=None, hangover=0,
                         divider="exact"):
    x = [int(v) for v in x]
    d = [int(v) for v in d]
    w = [0] * L
    buf = [0] * L
    w_max, w_min = 2**F - 1, -(2**F)
    s = G + 15 - F
    e_out, y_out, frozen = [], [], []
    hang = 0
    for n in range(len(x)):
        buf = [x[n]] + buf[:-1]
        p = sum(v * v for v in buf)
        acc = sum(w[k] * buf[k] for k in range(L))
        y = _sat16(_round_half_up(acc, 2**F))
        e = _sat16(d[n] - y)
        adapt = True
        if dtd_threshold_q15 is not None:
            if abs(d[n]) * Q15 > dtd_threshold_q15 * max(abs(v) for v in buf):
                hang = hangover
            if hang > 0:
                adapt = False
                hang -= 1
        if adapt:
            g = _gain(mu_q15 * e * 2**G, p + delta_int, divider)
            for k in range(L):
                w[k] = max(w_min, min(w_max, w[k] + _round_half_up(g * buf[k], 2**s)))
        e_out.append(e)
        y_out.append(y)
        frozen.append(not adapt)
    return e_out, y_out, w, frozen
