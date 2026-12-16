"""Fixed-point (integer-only) NLMS echo canceller.

Word lengths
------------
    x, d, y, e   : 16-bit signed, Q15            (value = int / 2**15)
    coefficients : (F+1)-bit signed, F fractional bits, range [-1, 1)
    FIR accumulator and update products : 64-bit signed intermediates
    input power P = sum(x^2) : exact integer, updated recursively

Arithmetic
----------
    y(n) = sat16( round( sum_k w_k * x(n-k) / 2**F ) )
    e(n) = sat16( d(n) - y(n) )
    g    = round( mu_q15 * e(n) * 2**G / (P + delta_int) )       one division per sample
    w_k <- sat( w_k + round( g * x(n-k) / 2**(G + 15 - F) ) )

Division options for g (`divider`)
----------------------------------
    "exact"  : exact integer division, rounded (reference behaviour)
    "recip"  : reciprocal of P + delta from a 16-entry table plus one
               Newton-Raphson step (two multiplies), then one multiply;
               relative error of the reciprocal below 2e-3
    "shift"  : 1 / (P + delta) replaced by 2**-k, k = bit length of P + delta;
               a single shift, but the effective step falls anywhere in
               (mu/2, mu]

Rounding is "add half, then arithmetic shift right" (round half up).
This is a Python model for verifying arithmetic and word lengths. It is not
DSP firmware: a real target would replace the 64-bit intermediates and the
exact division with whatever its instruction set offers.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

Q15 = 1 << 15
G = 30  # scaling of the normalised step g


def to_q15(x) -> np.ndarray:
    """Quantise real values in [-1, 1) to 16-bit Q15 integers (round, saturate)."""
    v = np.round(np.asarray(x, dtype=np.float64) * Q15)
    return np.clip(v, -Q15, Q15 - 1).astype(np.int16)


def _sat16(v: int) -> int:
    return -Q15 if v < -Q15 else (Q15 - 1 if v > Q15 - 1 else v)


def _rshift_round(v, s: int):
    """Round-half-up right shift; works for Python ints and int64 arrays."""
    if s == 0:
        return v
    return (v + (1 << (s - 1))) >> s


_RECIP_LUT = [((1 << 32) // ((1 << 16) + (2 * i + 1) * (1 << 11)) + 1) // 2 for i in range(16)]
# _RECIP_LUT[i] ~= 2**30 / m for a 16-bit mantissa m in [2**15 + i*2**11, 2**15 + (i+1)*2**11),
# taken at the middle of each interval.


def recip_q30(den: int):
    """Approximate 2**30 / mantissa(den) and return (r, k).

    den > 0 with bit length k is normalised to a 16-bit mantissa m in
    [2**15, 2**16) (truncating extra low bits), so den ~= m * 2**(k - 16) and
    1 / den ~= r * 2**-(14 + k). One Newton-Raphson step refines the table
    value: r1 = r0 * (2 - m * r0 / 2**30).
    """
    k = den.bit_length()
    m = den >> (k - 16) if k > 16 else den << (16 - k)
    r0 = _RECIP_LUT[(m >> 11) & 15]
    r1 = _rshift_round(r0 * ((1 << 31) - m * r0), 30)
    return r1, k


def _step_gain(num: int, den: int, divider: str) -> int:
    """g ~= num / den with the selected division method (den > 0)."""
    if divider == "exact":
        return (2 * num + den) // (2 * den)  # round(num / den)
    if divider == "recip":
        r, k = recip_q30(den)
        return _rshift_round(num * r, 14 + k)
    k = den.bit_length()  # "shift"
    return _rshift_round(num, k)


def nlms_fixed(
    x_q,
    d_q,
    L: int,
    mu_q15: int = Q15 // 2,
    coef_frac_bits: int = 23,
    delta_int: int = 1 << 24,
    dtd_threshold_q15: int | None = None,
    hangover: int = 0,
    freeze_mask=None,
    divider: str = "exact",
    h_true=None,
    snapshot_every: int = 160,
):
    """Run the fixed-point NLMS echo canceller.

    Parameters
    ----------
    x_q, d_q : int16 arrays (Q15).
    L : number of taps (L <= 1024).
    mu_q15 : step size in Q15 (16384 = 0.5).
    coef_frac_bits : F, fractional bits of the coefficients (15..31);
        the coefficient word length is F + 1 bits.
    delta_int : regularisation in the units of P (real value * 2**30).
    dtd_threshold_q15 : Geigel threshold T in Q15; None disables the detector.
    hangover : samples to keep adaptation frozen after a detection.
    freeze_mask : optional boolean array; adaptation is frozen wherever it
        is True (ideal "oracle" double-talk detector).
    divider : "exact", "recip" or "shift" (see module doc).
    h_true : optional true echo path (real values) for misalignment tracking.

    Returns
    -------
    dict with
        e, y : int16 output and echo estimate
        w : final integer taps, w[k] multiplies x(n-k)  (value = int / 2**F)
        frozen : boolean array, True where adaptation was frozen
        peak_bits : bits (sign included) needed by the largest value seen in
            the FIR accumulator ("acc"), the step gain g ("g") and the
            update products g * x ("update")
        mis_n, mis_db : misalignment trace (if h_true)
    """
    x_q = np.asarray(x_q)
    d_q = np.asarray(d_q)
    if x_q.dtype != np.int16 or d_q.dtype != np.int16:
        raise TypeError("x_q and d_q must be int16 (Q15); use to_q15()")
    if x_q.shape != d_q.shape or x_q.ndim != 1:
        raise ValueError("x_q and d_q must be 1-D arrays of the same length")
    F = int(coef_frac_bits)
    if not 15 <= F <= 31:
        raise ValueError("coef_frac_bits must be in 15..31")
    if not 1 <= L <= 1024:
        raise ValueError("L must be in 1..1024")
    if not 0 < mu_q15 <= Q15:
        raise ValueError("mu_q15 must be in 1..32768")
    if divider not in ("exact", "recip", "shift"):
        raise ValueError("divider must be 'exact', 'recip' or 'shift'")
    if delta_int < (1 << 14):
        # keeps |g * x| below 2**62 so the int64 products cannot overflow
        raise ValueError("delta_int must be at least 2**14")

    N = len(x_q)
    if freeze_mask is not None:
        freeze_mask = np.asarray(freeze_mask, dtype=bool)
        if freeze_mask.shape != x_q.shape:
            raise ValueError("freeze_mask must have the same length as x_q")
    xp = np.concatenate([np.zeros(L - 1, dtype=np.int64), x_q.astype(np.int64)])
    W = sliding_window_view(xp, L)  # W[n] = [x(n-L+1), ..., x(n)]
    w = np.zeros(L, dtype=np.int64)  # same (oldest-first) order as W[n]
    w_max = (1 << F) - 1
    w_min = -(1 << F)
    s_upd = G + 15 - F

    e = np.zeros(N, dtype=np.int16)
    y = np.zeros(N, dtype=np.int16)
    frozen = np.zeros(N, dtype=bool)
    P = 0
    hang = 0
    acc_peak = g_peak = upd_peak = 0

    track = h_true is not None
    if track:
        h_rev = np.zeros(L)
        hh = np.asarray(h_true, dtype=np.float64)[:L]
        h_rev[L - len(hh):] = hh[::-1]
        h_norm = np.linalg.norm(h_rev)
        mis_n, mis_db = [], []
        scale = 1.0 / (1 << F)

    for n in range(N):
        xv = W[n]
        x_new = int(xp[n + L - 1])
        x_old = int(xp[n - 1]) if n >= 1 else 0  # x(n-L), leaving the window
        P += x_new * x_new - x_old * x_old

        acc = int(xv @ w)
        acc_peak = max(acc_peak, abs(acc))
        yn = _sat16(_rshift_round(acc, F))
        dn = int(d_q[n])
        en = _sat16(dn - yn)
        y[n] = yn
        e[n] = en

        adapt = True
        if dtd_threshold_q15 is not None:
            x_max = int(np.abs(xv).max())
            if (abs(dn) << 15) > dtd_threshold_q15 * x_max:
                hang = hangover
            if hang > 0:
                adapt = False
                hang -= 1
        if freeze_mask is not None and freeze_mask[n]:
            adapt = False
        frozen[n] = not adapt

        if adapt and en != 0:
            num = (mu_q15 * en) << G
            den = P + delta_int
            g = _step_gain(num, den, divider)
            g_peak = max(g_peak, abs(g))
            if g != 0:
                prod = np.int64(g) * xv
                upd_peak = max(upd_peak, int(np.abs(prod).max()))
                w += _rshift_round(prod, s_upd)
                np.clip(w, w_min, w_max, out=w)

        if track and n % snapshot_every == 0:
            mis_n.append(n)
            mis_db.append(20 * np.log10(np.linalg.norm(h_rev - w * scale) / h_norm + 1e-300))

    out = {"e": e, "y": y, "w": w[::-1].copy(), "frozen": frozen,
           "peak_bits": {"acc": acc_peak.bit_length() + 1, "g": g_peak.bit_length() + 1,
                         "update": upd_peak.bit_length() + 1}}
    if track:
        out["mis_n"] = np.asarray(mis_n)
        out["mis_db"] = np.asarray(mis_db)
    return out
