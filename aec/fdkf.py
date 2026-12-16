"""Frequency-domain Kalman filter (FDKF) echo canceller, partitioned blocks.

Overlap-save with block length B, FFT size K = 2B and P partitions, so the
filter covers L = P * B taps. The adaptation is a Kalman filter run
independently in every frequency bin (the diagonal approximation of
Enzner & Vary, 2006), extended to partitions:

    X_p      FFT of the 2B input samples ending p blocks ago
    Y        = sum_p W_p X_p ;   y = last B samples of IFFT(Y)
    e        = d - y ;           E = FFT([0 ... 0, e])

    Psi_E    = smoothed |E|^2                        (output power)
    Psi_U    = 1/2 sum_p |X_p|^2 P_p                 (predicted residual echo)
    Psi_S    = max(Psi_E - Psi_U, floor * Psi_E)     (near-end speech + noise)

    mu_p     = P_p / (sum_q |X_q|^2 P_q + 2 Psi_S)   (Kalman gain per bin)
    W_p     <- W_p + constrain(mu_p X_p^* E)
    P_p     <- P_p (1 - mu_p |X_p|^2 / 2)
    W_p     <- A W_p ;  P_p <- A^2 P_p + (1 - A^2) |W_p|^2      (prediction)

P_p(k) is the filter's own estimate of how uncertain it still is in bin k.
The gain compares that uncertainty with the near-end power in the same bin,
so it shrinks wherever near-end speech is strong, without a separate
double-talk detector. "constrain" keeps every partition B taps long.
"""

from __future__ import annotations

import numpy as np


def fdkf(
    x,
    d,
    L: int = 512,
    block: int = 128,
    A: float = 0.9998,
    p0: float = 0.1,
    smooth: float = 0.8,
    floor: float = 0.01,
    w_init=None,
    adapt: bool = True,
    h_true=None,
    snapshot_every: int = 160,
):
    """Run the partitioned-block frequency-domain Kalman echo canceller.

    Parameters
    ----------
    x, d : far-end and microphone signals (1-D, real, same length).
    L : filter length in taps; must be a multiple of `block`.
    block : B, block length (hop) in samples; the FFT size is 2B.
    A : state transition factor (how fast the echo path may change).
    p0 : initial uncertainty of every coefficient spectrum.
    smooth : recursive smoothing factor of |E|^2 (per block).
    (The defaults A = 0.9998 and smooth = 0.8 were chosen on scenario A;
    see experiments/tune_kalman.py.)
    floor : lower limit of Psi_S as a fraction of Psi_E.
    w_init : optional initial filter (time domain, up to L taps).
    adapt : False keeps the filter fixed (used to test the filtering path).
    h_true : optional true echo path for misalignment tracking.

    Returns
    -------
    dict with
        e, y : output and echo estimate (same length as x)
        w : final time-domain filter (L taps, w[k] multiplies x(n-k))
        P : array (n_blocks, partitions, B + 1), the prior uncertainty used
            in each block (needed by the residual echo suppressor)
        block : B
        mis_n, mis_db : misalignment trace (if h_true)
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if x.shape != d.shape or x.ndim != 1:
        raise ValueError("x and d must be 1-D arrays of the same length")
    B = int(block)
    if L % B != 0:
        raise ValueError("L must be a multiple of block")
    if not 0 < A <= 1:
        raise ValueError("A must be in (0, 1]")
    Pn = L // B
    K = 2 * B
    n_in = len(x)
    nb = -(-n_in // B)                           # the last block is zero-padded
    x = np.concatenate([x, np.zeros(nb * B - n_in)])
    d = np.concatenate([d, np.zeros(nb * B - n_in)])
    nbin = B + 1

    W = np.zeros((Pn, nbin), dtype=complex)      # one-sided spectra (rfft)
    if w_init is not None:
        wi = np.zeros(L)
        wv = np.asarray(w_init, dtype=np.float64)[:L]
        wi[: len(wv)] = wv
        W = np.fft.rfft(np.concatenate([wi.reshape(Pn, B), np.zeros((Pn, B))], axis=1), axis=1)
    Pk = np.full((Pn, nbin), float(p0))
    Xh = np.zeros((Pn, nbin), dtype=complex)     # Xh[p] = input spectrum p blocks ago
    psi_e = np.zeros(nbin)
    e = d.copy()
    y = np.zeros_like(d)
    P_hist = np.zeros((nb, Pn, nbin))
    xbuf = np.zeros(K)

    track = h_true is not None
    if track:
        h = np.zeros(L)
        hh = np.asarray(h_true, dtype=np.float64)[:L]
        h[: len(hh)] = hh
        h_norm = np.linalg.norm(h)
        mis_n, mis_db = [], []
        next_snap = 0

    for b in range(nb):
        s = b * B
        xbuf[:B] = xbuf[B:]
        xbuf[B:] = x[s:s + B]
        Xh[1:] = Xh[:-1]
        Xh[0] = np.fft.rfft(xbuf)
        P_hist[b] = Pk

        Y = np.sum(W * Xh, axis=0)
        yb = np.fft.irfft(Y, K)[B:]
        eb = d[s:s + B] - yb
        y[s:s + B] = yb
        e[s:s + B] = eb
        E = np.fft.rfft(np.concatenate([np.zeros(B), eb]))

        if not adapt:
            continue
        X2 = np.abs(Xh) ** 2
        xp_sum = np.sum(X2 * Pk, axis=0)
        psi_e = smooth * psi_e + (1 - smooth) * np.abs(E) ** 2
        psi_s = np.maximum(psi_e - 0.5 * xp_sum, floor * psi_e)
        mu = Pk / (xp_sum + 2 * psi_s + 1e-20)

        G = mu * np.conj(Xh) * E                 # unconstrained update, per partition
        g = np.fft.irfft(G, K, axis=1)
        g[:, B:] = 0.0                           # keep B taps per partition
        W += np.fft.rfft(g, axis=1)
        Pk = Pk * (1 - 0.5 * mu * X2)

        W *= A
        Pk = A * A * Pk + (1 - A * A) * np.abs(W) ** 2

        if track and s >= next_snap:
            w_t = np.fft.irfft(W, K, axis=1)[:, :B].reshape(-1)
            mis_n.append(s)
            mis_db.append(20 * np.log10(np.linalg.norm(h - w_t) / h_norm + 1e-300))
            next_snap += snapshot_every

    w_t = np.fft.irfft(W, K, axis=1)[:, :B].reshape(-1)
    out = {"e": e[:n_in], "y": y[:n_in], "w": w_t, "P": P_hist, "block": B}
    if track:
        out["mis_n"] = np.asarray(mis_n)
        out["mis_db"] = np.asarray(mis_db)
    return out
