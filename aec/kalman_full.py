"""Time-domain Kalman filter echo canceller with the full covariance matrix.

The frequency-domain Kalman filter in fdkf.py keeps one uncertainty value
per frequency bin and partition (a diagonal approximation). This module
keeps the full L x L covariance matrix P of the coefficient error instead.
That is the exact Kalman filter for the model

    w(n+1) = w(n) + process noise        (variance q per coefficient)
    d(n)   = w(n)^T x(n) + s(n)          s = near-end speech + noise

    e     = d - w^T x
    m     = max(Psi_E, e^2)                            output power
    r     = max(m - x^T P x, floor * m)                near-end power
    k     = P x / (x^T P x + r)                        Kalman gain
    w    <- w + k e
    P    <- P - k (P x)^T + q I

Psi_E is e^2 smoothed over about 60 ms. Taking the larger of Psi_E and e^2
lowers the gain in the same sample in which near-end speech starts. The
lower limit floor * m keeps the filter from treating a sample as free of
noise while it is still converging, which would make P shrink too fast.
With q = 0 this is recursive least squares in which every sample is
weighted by 1 / r, so samples with loud near-end speech count very little.

A filter this sure of itself does not notice when the echo path changes:
the error rises, r rises with it and the gain stays small. A shadow filter
handles that case. A plain NLMS filter with a small step size runs next to
the Kalman filter. If its error stays `shadow_margin_db` below the Kalman
filter's error for `shadow_hold` samples, the path must have changed: the
Kalman filter takes over the shadow coefficients and starts again with
P = p0 I. The step size is small so that the shadow filter cannot follow
near-end speech, which would trigger the test during double-talk.

Cost: about 1.5 L^2 multiply-adds per sample (L = 512: about 400 000,
against about 1 000 for NLMS). Floating point only.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import blas


def kalman_full(
    x,
    d,
    L: int = 512,
    p0: float = 1e-4,
    q: float = 1e-14,
    smooth: float = 0.999,
    floor: float = 0.1,
    shadow_mu: float | None = 0.1,
    shadow_delta: float = 2.0**-6,
    shadow_margin_db: float = 6.0,
    shadow_hold: int = 1600,
    h_true=None,
    snapshot_every: int = 160,
):
    """Run the full-covariance Kalman echo canceller.

    Parameters
    ----------
    x, d : far-end and microphone signals (1-D, real, same length).
    L : filter length in taps.
    p0 : initial variance of every coefficient (P starts as p0 * I).
    q : process noise variance added to every coefficient per sample.
    (The defaults p0 = 1e-4, q = 1e-14 and floor = 0.1 were chosen on
    scenario A; see experiments/tune_kalman_full.py.)
    smooth : recursive smoothing factor of e^2 (per sample).
    floor : lower limit of the near-end power estimate r as a fraction of
        the output power m.
    shadow_mu : step size of the shadow NLMS filter; None switches the
        path-change detection off.
    shadow_delta : regularisation of the shadow filter's normalisation.
    shadow_margin_db, shadow_hold : the shadow filter's smoothed error power
        must stay this many dB below the Kalman filter's for this many
        samples before the Kalman filter is restarted.
    h_true : optional true echo path for misalignment tracking.

    Returns
    -------
    dict with
        e, y : output and echo estimate (same length as x)
        w : final filter (L taps, w[k] multiplies x(n-k))
        resets : sample indices at which the shadow filter restarted the
            Kalman filter
        max_run : longest run of samples in which the shadow filter met the
            margin (a reset needs `shadow_hold`)
        mis_n, mis_db : misalignment trace (if h_true)
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if x.shape != d.shape or x.ndim != 1:
        raise ValueError("x and d must be 1-D arrays of the same length")
    if p0 <= 0 or q < 0:
        raise ValueError("p0 must be positive and q non-negative")
    if not 0 < floor <= 1:
        raise ValueError("floor must be in (0, 1]")
    N = len(x)
    L = int(L)
    # xr[N - 1 - n : N - 1 - n + L] is [x(n), x(n-1), ..., x(n-L+1)]
    xr = np.concatenate([np.zeros(L - 1), x])[::-1].copy()

    P = np.asfortranarray(np.eye(L) * p0)        # only the upper triangle is used
    diag = np.arange(L) * (L + 1)
    w = np.zeros(L)
    e = np.zeros(N)
    y = np.zeros(N)
    psi_e = 0.0

    use_shadow = shadow_mu is not None
    ws = np.zeros(L)
    pm = ps = 0.0
    run = max_run = 0
    margin = 10 ** (-shadow_margin_db / 10)
    resets = []

    track = h_true is not None
    if track:
        h = np.zeros(L)
        hh = np.asarray(h_true, dtype=np.float64)[:L]
        h[: len(hh)] = hh
        h_norm = np.linalg.norm(h)
        mis_n, mis_db = [], []

    for n in range(N):
        xv = xr[N - 1 - n:N - 1 - n + L]
        yn = float(w @ xv)
        en = d[n] - yn
        y[n] = yn
        e[n] = en

        Px = blas.dsymv(1.0, P, xv, lower=0)
        s = float(xv @ Px)                        # predicted residual echo power
        psi_e = smooth * psi_e + (1 - smooth) * en * en
        m = max(psi_e, en * en)
        r = max(m - s, floor * m)
        g = 1.0 / (s + r + 1e-30)
        w += (g * en) * Px
        P = blas.dsyr(-g, Px, a=P, lower=0, overwrite_a=1)
        if q:
            P.ravel(order="F")[diag] += q

        if use_shadow:
            es = d[n] - float(ws @ xv)
            ws += (shadow_mu * es / (float(xv @ xv) + shadow_delta)) * xv
            pm = smooth * pm + (1 - smooth) * en * en
            ps = smooth * ps + (1 - smooth) * es * es
            run = run + 1 if ps < margin * pm else 0
            max_run = max(max_run, run)
            if run >= shadow_hold:                # the echo path has changed
                w = ws.copy()
                P = np.asfortranarray(np.eye(L) * p0)
                pm = ps                           # both filters are equal now: compare afresh
                run = 0
                resets.append(n)

        if track and n % snapshot_every == 0:
            mis_n.append(n)
            mis_db.append(20 * np.log10(np.linalg.norm(h - w) / h_norm + 1e-300))

    out = {"e": e, "y": y, "w": w, "resets": resets, "max_run": max_run}
    if track:
        out["mis_n"] = np.asarray(mis_n)
        out["mis_db"] = np.asarray(mis_db)
    return out
