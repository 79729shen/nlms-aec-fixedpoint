"""Floating-point NLMS echo canceller (the golden / reference model).

Signal model
------------
    x(n) : far-end signal played by the loudspeaker
    d(n) : microphone signal = echo + near-end speech + noise
    y(n) : echo estimate   = w^T x_vec(n)
    e(n) : output          = d(n) - y(n)

NLMS update (only while the double-talk detector allows it)
-----------------------------------------------------------
    w <- w + mu * e(n) * x_vec(n) / (x_vec(n)^T x_vec(n) + delta)

Double-talk detector (Geigel)
-----------------------------
    double-talk is declared when |d(n)| > T * max|x(n-k)|, k = 0..L-1,
    and adaptation stays frozen for `hangover` samples afterwards.

Step-size control from a residual-echo estimate (optional)
----------------------------------------------------------
    The step that minimises the expected misalignment is approximately
        mu_opt(n) = E[u^2(n)] / E[e^2(n)],   u = residual echo = echo - y.
    E[e^2] is a short-time average of e^2. E[u^2] is not observable, so it is
    estimated as  sigma_x^2 * ||h - w||^2,  with the system distance taken from
    the first D taps ("delay coefficients"): the true echo path is zero there
    (bulk delay), so whatever the filter holds in them is pure error, assumed
    to be spread evenly over all L taps:
        ||h - w||^2  ~=  (L / D) * sum_{k<D} w_k^2
    Near-end speech raises E[e^2] but not the estimate of E[u^2], so the step
    shrinks automatically during double-talk. Requires a known bulk delay of at
    least D samples (in practice an artificial delay in the microphone path).
    The estimate cannot start from w = 0 (the delay taps are still zero), so
    the first `warmup` samples use the fixed step mu.
    Known limitation: a change of the echo path does not show up in the delay
    taps, so it is not detected.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def nlms_float(
    x,
    d,
    L: int,
    mu: float = 0.5,
    delta: float = 2.0**-6,
    dtd_threshold: float | None = None,
    hangover: int = 0,
    freeze_mask=None,
    step_control: str = "fixed",
    delay_taps: int = 32,
    mu_min: float = 0.001,
    power_tau: int = 320,
    warmup: int = 8000,
    h_true=None,
    snapshot_every: int = 160,
):
    """Run the floating-point NLMS echo canceller.

    Parameters
    ----------
    x, d : 1-D arrays of equal length (real values, nominally in [-1, 1)).
    L : number of filter taps.
    mu : step size (0 < mu < 2).
    delta : regularisation added to the input power.
    dtd_threshold : Geigel threshold T; None disables the detector.
    hangover : samples to keep adaptation frozen after a detection.
    freeze_mask : optional boolean array; adaptation is frozen wherever it
        is True. Used to emulate an ideal ("oracle") double-talk detector.
    step_control : "fixed" (step = mu) or "residual_echo" (step estimated
        from the delay coefficients, limited to [mu_min, mu]; see module doc).
    delay_taps : D, number of leading taps known to be zero in the true path.
    mu_min : lower step limit; keeps the filter from staying at w = 0, where
        the estimate of the residual echo would be zero.
    power_tau : time constant, in samples, of the average of e^2.
    warmup : number of initial samples that use the fixed step mu.
    h_true : optional true echo path; if given, misalignment is recorded
        every `snapshot_every` samples.

    Returns
    -------
    dict with
        e : output (error) signal
        y : echo estimate
        w : final filter taps, w[k] multiplies x(n-k)
        frozen : boolean array, True where adaptation was frozen
        mis_n, mis_db : sample indices and misalignment in dB (if h_true)
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if x.shape != d.shape or x.ndim != 1:
        raise ValueError("x and d must be 1-D arrays of the same length")
    N = len(x)
    if step_control not in ("fixed", "residual_echo"):
        raise ValueError("step_control must be 'fixed' or 'residual_echo'")
    if step_control == "residual_echo" and not 0 < delay_taps < L:
        raise ValueError("delay_taps must be in 1..L-1")
    if freeze_mask is not None:
        freeze_mask = np.asarray(freeze_mask, dtype=bool)
        if freeze_mask.shape != x.shape:
            raise ValueError("freeze_mask must have the same length as x")

    # W[n] = [x(n-L+1), ..., x(n)]  (oldest first); taps are stored in the same order.
    xp = np.concatenate([np.zeros(L - 1), x])
    W = sliding_window_view(xp, L)
    w = np.zeros(L)

    e = np.zeros(N)
    y = np.zeros(N)
    frozen = np.zeros(N, dtype=bool)
    step = np.zeros(N)
    hang = 0
    lam = np.exp(-1.0 / power_tau)
    e_pow = 0.0

    track = h_true is not None
    if track:
        h_rev = np.zeros(L)
        hh = np.asarray(h_true, dtype=np.float64)[:L]
        h_rev[L - len(hh):] = hh[::-1]
        h_norm = np.linalg.norm(h_rev)
        mis_n, mis_db = [], []

    for n in range(N):
        xv = W[n]
        yn = xv @ w
        en = d[n] - yn
        y[n] = yn
        e[n] = en

        adapt = True
        if dtd_threshold is not None:
            if abs(d[n]) > dtd_threshold * np.abs(xv).max():
                hang = hangover
            if hang > 0:
                adapt = False
                hang -= 1
        if freeze_mask is not None and freeze_mask[n]:
            adapt = False
        frozen[n] = not adapt

        p_x = xv @ xv
        if step_control == "residual_echo":
            e_pow = lam * e_pow + (1 - lam) * en * en
            # taps are stored oldest-first, so the first D taps (k < D) sit at the end
            dist = (L / delay_taps) * (w[L - delay_taps:] @ w[L - delay_taps:])
            u_pow = (p_x / L) * dist
            if n < warmup or e_pow <= 0:
                mu_n = mu
            else:
                mu_n = min(mu, max(mu_min, u_pow / e_pow))
        else:
            mu_n = mu

        if adapt:
            step[n] = mu_n
            w += (mu_n * en / (p_x + delta)) * xv

        if track and n % snapshot_every == 0:
            mis_n.append(n)
            mis_db.append(20 * np.log10(np.linalg.norm(h_rev - w) / h_norm + 1e-300))

    out = {"e": e, "y": y, "w": w[::-1].copy(), "frozen": frozen, "step": step}
    if track:
        out["mis_n"] = np.asarray(mis_n)
        out["mis_db"] = np.asarray(mis_db)
    return out
